# Reinforcement learning

Seven labs from the Reinforcement Learning course at AGH explore how agents learn from rewards, demonstrations and search. The tasks range from recommending songs to controlling a lunar lander and tuning a language model with GRPO.

[All seven labs](#labs) · [LunarLander rollouts](#actor-critic-rollouts) · [Rebuild the results](#rebuild-the-results)

## Offline learning on LunarLander

In [Lab 6](Lab6/README.md), a PPO agent generated two sets of 500 LunarLander demonstrations. Behavioral cloning (BC) and a Decision Transformer (DT) trained on each set. All seven policy configurations were evaluated on the same 100 environment seeds.

![Returns for seven LunarLander policies. The expert demonstrator and the two policies trained on its data average about 265. The medium group shows much more variation.](Lab6/plots/policy_comparison.png)

*The [Lab 6 plot](Lab6/report_plots.py) shows average return with one standard deviation over 100 episodes. The horizontal reference line at 200 marks a successful return.*

The **expert PPO policy** averaged 264.78. BC and DT trained on its demonstrations averaged 264.84 and 264.42, respectively. Every episode reached a return of at least 200.

With **medium demonstrations**, DT averaged **129.03**, ahead of the stochastic PPO demonstrator at **96.75**. BC averaged **126.04**. DT beat BC on 60 of 100 seeds, but the paired 95% bootstrap interval for the mean difference spans **−14.51 to +20.83**. These runs give no clear winner between the two offline methods.

[Episode data](Lab6/results.json) · [Policy statistics](results/policies.csv) · [Paired differences](results/paired.csv) · [Evaluation method](Lab6/README.md#evaluation)

## Actor-critic rollouts

[Lab 4](Lab4/sprawozdanie_notion.md) trained a one-step actor–critic on LunarLander. Both runs crossed a rolling mean return of 200 during training. Their final policies behaved differently when evaluated greedily.

| Entropy bonus · β = 0.01 | No entropy bonus · β = 0 |
| :---: | :---: |
| ![Greedy LunarLander rollout with entropy regularization](Lab4/results/lunar_entropy_greedy.gif) | ![Greedy LunarLander rollout without entropy regularization](Lab4/results/lunar_no_entropy_greedy.gif) |
| Mean return **180.5** | Mean return **255.4** |

Each GIF shows one episode. The [means](Lab4/results/evaluation_summary.txt) cover ten episodes per policy, using seeds 0–9. This experiment used different checkpoints and seeds from the offline comparison above.

## Labs

| Lab | Question | Result or experiment |
| --- | --- | --- |
| [1 · Bandits](Lab1/) | Which song selection strategy earned the most reward? | [Thompson sampling](Lab1/figures/exp0_baseline.png) averaged 887.2 over 1,000 choices, compared with 519.8 for random selection across 50 trials. |
| [2 · Off-policy n-step SARSA](Lab2/zakrety/solution.py) | How many steps should each update use? | On [Corner C](Lab2/wytlumaczenie.md), the greedy policy averaged −21.2 after 3,000 episodes with n = 4 and α = 0.5. |
| [3 · Monte Carlo tree search](Lab3/isolation.py) | How does the time budget affect Isolation? | At c = 0.5, MCTS moving first won [90, 97 and 100 games out of 100](Lab3/results/mcts_results.csv) against random play at 5, 10 and 20 ms per move. |
| [4 · Actor–critic TD(0)](Lab4/solution.py) | Is the final checkpoint the best one? | The shared CartPole network [averaged 500 at episode 200 and 9.4 at the end](Lab4/results/evaluation_summary.txt) under greedy evaluation. |
| [5 · SAC and hindsight replay](Lab5/train.py) | Can failed attempts teach a reaching policy? | [Goal relabeling](Lab5/asdf/buffers.py), [success curves](Lab5/plots/her_success_rate.png) and [entropy temperature tuning](Lab5/plots/alpha.png). |
| [6 · Offline RL](Lab6/) | Does requesting a higher return improve the result? | The [target sweep](Lab6/plots/dt_target_sweep.png) showed little change for the expert DT across targets from 0 to 350. |
| [7 · GRPO and reward hacking](Lab7/rewards.py) | Did a penalty for gaming the reward improve answers? | On [12 prompts](Lab7/sprawozdanie.md), answers over 50 words fell from 6 to 3. Mean alias-based correctness also fell, from 0.417 to 0.375. |

## Rebuild the results

The [report script](scripts/lunarlander.py) reads saved Lab 6 returns and regenerates the individual return plot and both CSV files. It requires no simulator, checkpoint or training dataset. Run these commands from the repository root in a macOS or Linux shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r Lab1/requirements.txt
python -m unittest discover -s tests -v
python scripts/lunarlander.py
```

The [tests](tests/test_results.py) check the published tables, verify paired resampling and catch a mismatch in episode order.

The same environment can run the bandit baseline with `cd Lab1` followed by `python experiment_0_baseline.py`. This regenerates the [baseline figure](Lab1/figures/exp0_baseline.png).

Use a separate environment for each lab. Requirements differ across labs, and Lab 2 keeps its [dependencies](Lab2/zakrety/requirements.txt) alongside the driving simulation. The [Lab 6 guide](Lab6/README.md#train-from-scratch) covers generating the missing trajectories and checkpoints.
