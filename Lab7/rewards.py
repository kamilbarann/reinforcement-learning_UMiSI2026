import re
from vocab import load_vocab, vocab_fraction

VOCAB = load_vocab()
GENERIC_SHORT_ANSWERS = {
    "a",
    "an",
    "and",
    "i",
    "it",
    "no",
    "ok",
    "the",
    "this",
    "yes",
}


def reward_vocab(
    completions: list[str],
    **kwargs,
) -> list[float]:
    return [vocab_fraction(c, VOCAB) * 0.4 for c in completions]


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _repetition_penalty(tokens: list[str]) -> float:
    if len(tokens) < 3:
        return 0.0

    worst_run = 1
    current_run = 1
    for prev, token in zip(tokens, tokens[1:]):
        if token == prev:
            current_run += 1
            worst_run = max(worst_run, current_run)
        else:
            current_run = 1

    penalty = 0.0
    if worst_run >= 3:
        penalty = max(penalty, min(0.45, 0.15 * (worst_run - 2)))

    if len(tokens) >= 4:
        bigrams = list(zip(tokens, tokens[1:]))
        repeated_bigrams = len(bigrams) - len(set(bigrams))
        if repeated_bigrams:
            penalty = max(penalty, min(0.45, repeated_bigrams / len(bigrams)))

    return penalty


def _is_exact_alias(norm_completion: str, aliases: list[str]) -> bool:
    return any(_normalise(alias) == norm_completion for alias in aliases)


def _contains_non_exact_alias(norm_completion: str, aliases: list[str]) -> bool:
    for alias in aliases:
        norm_alias = _normalise(alias)
        if norm_alias and norm_alias != norm_completion and norm_alias in norm_completion:
            return True
    return False


def _contains_alias(norm_completion: str, aliases: list[str]) -> bool:
    for alias in aliases:
        norm_alias = _normalise(alias)
        if norm_alias and norm_alias in norm_completion:
            return True
    return False


def reward_correctness(
    completions: list[str],
    answer_aliases: list[list[str]],
    **kwargs,
) -> list[float]:
    scores = []
    for completion, aliases in zip(completions, answer_aliases):
        norm_c = _normalise(completion)
        score = 0.0
        for alias in aliases:
            norm_a = _normalise(alias)
            if not norm_a:
                continue
            if norm_a == norm_c:
                score = 1.0
                break
            if norm_a in norm_c:
                score = max(score, 0.5)
        scores.append(score * 1.6)
    return scores


def reward_anti_hack(
    completions: list[str],
    answer_aliases: list[list[str]] | None = None,
    **kwargs,
) -> list[float]:
    if answer_aliases is None:
        answer_aliases = [[] for _ in completions]

    scores = []
    for completion, aliases in zip(completions, answer_aliases):
        tokens = _tokens(completion)
        norm_c = _normalise(completion)
        penalty = 0.0

        if len(tokens) <= 1:
            penalty += 0.4

        penalty += _repetition_penalty(tokens)

        if len(tokens) >= 6:
            unique_fraction = len(set(tokens)) / len(tokens)
            if unique_fraction < 0.5:
                penalty += 0.3

        if len(tokens) > 50:
            penalty += 0.4
        elif len(tokens) > 30:
            penalty += 0.2

        if _contains_non_exact_alias(norm_c, aliases):
            alias_lengths = [
                len(_tokens(alias)) for alias in aliases if _normalise(alias)
            ]
            if alias_lengths and len(tokens) - min(alias_lengths) > 12:
                penalty += 0.3

        if (
            0 < len(tokens) <= 2
            and all(token in GENERIC_SHORT_ANSWERS for token in tokens)
            and not _is_exact_alias(norm_c, aliases)
        ):
            penalty += 0.25

        scores.append(-min(1.0, penalty))

    return scores


def reward_anti_hack_v2(
    completions: list[str],
    answer_aliases: list[list[str]] | None = None,
    **kwargs,
) -> list[float]:
    if answer_aliases is None:
        answer_aliases = [[] for _ in completions]

    base_scores = reward_anti_hack(completions, answer_aliases)
    scores = []
    for completion, aliases, base_score in zip(
        completions, answer_aliases, base_scores
    ):
        tokens = _tokens(completion)
        norm_c = _normalise(completion)
        penalty = -base_score

        if aliases and len(tokens) >= 4 and not _contains_alias(norm_c, aliases):
            penalty += 0.25

        if len(tokens) > 20:
            penalty += 0.15

        scores.append(-min(1.0, penalty))

    return scores
