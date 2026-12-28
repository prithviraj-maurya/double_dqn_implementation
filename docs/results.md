# Results

## Run 1: standard DQN on Pong (23 December 2026)

**In short:** after 2M steps (1.4 hours on a Mac mini), the agent beats the
built-in Pong opponent every time. It won all 30 evaluation games, by 19.8
points on average with epsilon 0.01 and by 17.3 with epsilon 0.05.

The score is the agent's points minus the opponent's. A game ends at 21 points,
so it runs from -21 to +21.

![Score and mean Q-value during training](images/pong_training.png)

### Losing: the untrained agent

The network before any training. Its paddle (green, right) sits stuck at the
bottom while the ball goes past. This game ended 21-0 to the opponent.

![Untrained agent at 1-0, 10-0 and 20-0 down](images/losing_untrained.png)

### Winning: the trained agent

The same game setup after 2M steps. This game ended 21-5 to the agent.

![Trained agent at 1-0, 10-3 and 20-5 up](images/winning_trained.png)

### How it wins a point

About 1.8 seconds of play, left to right. At 3-3 the agent meets the ball low,
sends it back at a steep angle, and the opponent's paddle can't get up in time.

![Five frames in which the agent goes from 3-3 to 4-3](images/winning_point.png)

To record a full game: `python -m dqn.evaluate pretrained/pong_standard.pt --episodes 1 --video videos/pong.mp4`

### Evaluation

Whole games, true scores, no learning.

| Agent | Epsilon | Games | Mean | Std. dev. | Min | Max | Won |
|---|---|---|---|---|---|---|---|
| Untrained | 0.05 | 30 | -21.0 | 0.2 | -21 | -20 | 0 |
| Trained | 0.05 | 30 | 17.3 | 2.5 | 11 | 21 | 30 |
| Trained | 0.01 | 30 | **19.8** | 1.2 | 17 | 21 | 30 |

- **Random moves cost about 2.5 points a game.** The two trained rows are the
  same network. Only the share of random moves differs: 1 in 20 or 1 in 100.
- **Compared with the 2013 paper:** it reports 20 at epsilon 0.05, against 17.3
  here. This agent trained on 8M frames, the paper's on 10M, and the network,
  optimizer and other settings differ too.

### Training progress

| Steps | Mean score | What was happening |
|---|---|---|
| 0 - 100k | -20.3 | Mostly random play |
| 500k - 600k | -16.8 | Starting to return the ball |
| 1.0M - 1.1M | -12.1 | Slow progress |
| 1.2M - 1.3M | 0.6 | About even with the opponent |
| 1.4M - 1.5M | 17.9 | Winning easily |
| 1.9M - 2.0M | 19.7 | Levelled off near the maximum |

- **Progress is not steady.** Most of the gain came between 1.1M and 1.4M steps.
  Stopping at 1M would have looked like failure.
- **Mean Q first falls, then rises.** It drops to about -1 while the agent learns
  that it usually loses points, then climbs as it starts winning them.
- **Mean Q ends near 1.6, not 20.** With gamma = 0.99, a point 100 steps away
  counts for only 0.37, so Q reflects the next point or two, not the final score.

### Setup

| | |
|---|---|
| Machine | Mac mini (Apple silicon), 10 CPU cores, 16 GB RAM, PyTorch 2.16 on the GPU (`mps`) |
| Time | 1.4 hours, about 390 steps per second |
| Algorithm | Standard DQN with replay buffer and target network |
| Input | 4 stacked 84x84 grayscale frames, one action per 4 emulator frames |
| Network | Conv 32 (8x8, stride 4), 64 (4x4, stride 2), 64 (3x3, stride 1), then 512 units: 1.69M parameters |
| Steps | 2,000,000 (8M frames), 983 games |
| Replay buffer | 100,000 transitions, learning starts at step 20,000 |
| Epsilon | 1.0 to 0.01 over the first 200,000 steps |
| Optimizer | Adam, learning rate 1e-4, batch size 32 |
| Loss | Mean squared TD error, gamma 0.99, rewards clipped to -1, 0, +1 |
| Updates | One per 4 steps, target network synced every 1,000 steps |
| Seed | 1 |

```bash
caffeinate -i python -m dqn.train pong
python -m dqn.evaluate pretrained/pong_standard.pt --episodes 30 --epsilon 0.01
```

### Limits of this result

- **One seed.** DQN results vary between seeds, so this shows that the code
  works, not how well DQN does on Pong on average.
- **The final checkpoint was used**, not the best one.

---

## Run 2: Double DQN on Pong (24-25 December 2026)

**In short:** Double DQN learned Pong and finished training at about the same
score as run 1. But it has a weak spot that training scores didn't show: its
paddle can get stuck at the top wall, and then it loses point after point. One
run of each version can't say which algorithm is better.

Same setup as run 1, with one change: the online network chooses the next action
and the target network scores it. Training took 1.7 hours.

![Training score and mean Q-value for both runs](images/standard_vs_double.png)

| | Run 1, standard | Run 2, double |
|---|---|---|
| 20-game average first above 0 | 1.23M steps | 1.52M steps |
| Mean score, last 100k steps | 19.7 | 19.3 |
| Mean Q, last 100k steps | 1.58 | 1.23 |

### The surprise: good in training, much worse in evaluation

Training ended at about 19, but the first evaluation (30 games, epsilon 0.05)
averaged only 10.5, with one game at -18. Playing 50 games at each epsilon showed
why. Each dot is one game:

![Scores of all 200 evaluation games](images/eval_scores.png)

| Agent | Epsilon | Mean | Median | Min | Won | Games with 8+ points lost in a row |
|---|---|---|---|---|---|---|
| Standard | 0.01 | 20.2 | 21 | 17 | 50 of 50 | 0 |
| Double | 0.01 | 19.0 | 20 | -1 | 49 of 50 | 1 |
| Standard | 0.05 | 17.1 | 17 | 11 | 50 of 50 | 0 |
| Double | 0.05 | 12.1 | 15 | -20 | 47 of 50 | 10 |

The agent isn't a bit worse in every game. It plays well in most games and
collapses in some.

### Losing: the same mistake, over and over

Five points lost in a row, from 4-16 to 9-16, each shown just before the ball
goes past. The pictures are identical except for the score.

![Five lost points in a row with the paddle stuck at the top](images/losing_streak.png)

What happens:

1. The paddle ends up against the top wall, for example after an unlucky random
   move and a lost point.
2. The next ball comes in just below it. The best action is to move down, but the
   network prefers to stay up. The ball goes past.
3. The game is deterministic, so the next serve is the same, the network sees the
   same pictures and picks the same actions. Here each lost point took exactly
   35 steps.
4. The loop ends only when something changes the timing, usually a random move
   that happens to help.

In five of the six streaks inspected, the paddle was at the very top at least
half the time. Here is one of those streaks:

![The agent stuck at the top wall](images/agent_stuck.gif)

To find such games: `python scripts/losing_streaks.py pretrained/pong_double.pt`

### Why epsilon matters so much here

A random move can push the agent into the loop, and one can also get it out. At
epsilon 0.05 there are five times as many random moves as at 0.01, so it gets
into trouble far more often: 10 games in 50 instead of 1.

### Why training didn't show it

- **Training ended at epsilon 0.01**, where the loop is rare.
- **The buffer forgets** (likely, not tested). It holds the last 100,000 steps,
  about 55 games at the end of training. Once the agent wins nearly every game,
  almost no stuck-at-the-top situations are left to learn from, so nothing
  corrects those Q-values.
- **This run took off later** (runs 3 to 6 suggest this isn't the main reason), so it had about 480k steps of winning play to fix
  its weak spots, against about 770k for run 1.

### Did Double DQN do its job?

Its purpose is to reduce overestimated Q-values, and mean Q was lower throughout.
Part of that could be because the agent was worse for much of the run. But it's
also lower at similar scores: about 1.1 against 1.23 while each averaged 18. That
fits less overestimation. It doesn't prove it.

### Mistakes along the way, and what now prevents them

| Mistake | Effect | Now prevented by |
|---|---|---|
| First version of Double DQN used `q_net` both to choose and to score, so the target network did nothing | Caught before training | `test_double_dqn_loss_by_hand` |
| The `pong` preset was set to `double=True` too | The next "standard" run would have been Double DQN | `test_only_the_double_preset_uses_double_dqn`, and the algorithm is in the run name |
| `FireOnReset` was inside `LifeLossIsTerminal` | None on Pong. In Breakout, the ball would not be launched after a lost life | Wrapper order fixed, `test_breakout_ball_is_launched_again_after_a_lost_life` |
| Only the last checkpoint was kept | No way to tell whether the weak spot was always there | Every 100k-step checkpoint is kept |

### Lessons

1. **Look at every score, not only the mean.** 12.1 looks like a mediocre player.
   It's really a good player that sometimes breaks.
2. **Evaluate in slightly different conditions from training.** The higher
   epsilon is what exposed the problem.
3. **A high score doesn't mean the agent understands the game.** It has learned
   what to do in situations it sees often.
4. **One run is one sample.** The only change was the algorithm, but the random
   path through training also differed.

---

## Runs 3 to 6: is it the algorithm or luck? (26-28 December 2026)

**In short:** mostly luck. With three seeds each, the two algorithms score about
the same, and both can fall into losing loops. What did hold up is that Double
DQN's Q-values are lower for every seed.

Both versions were trained with two more seeds, everything else unchanged.

![Training score and mean Q-value of all six runs](images/seeds_training.png)

50 full games per agent and epsilon, on the same starting seeds:

| Agent | Mean, epsilon 0.01 | Mean, epsilon 0.05 | Won at 0.05 | Games with 8+ points lost in a row, at 0.05 | Mean Q, last 100k steps |
|---|---|---|---|---|---|
| Standard, seed 1 | 20.2 | 17.1 | 50 | 0 | 1.58 |
| Standard, seed 2 | 16.4 | 11.9 | 48 | 0 | 1.31 |
| Standard, seed 3 | 19.7 | 15.2 | 48 | 7 | 1.43 |
| **Standard, mean** | **18.8** | **14.7** | | | **1.44** |
| Double, seed 1 | 19.0 | 12.1 | 47 | 10 | 1.23 |
| Double, seed 2 | 17.6 | 12.2 | 49 | 0 | 1.05 |
| Double, seed 3 | 19.2 | 16.6 | 50 | 0 | 1.36 |
| **Double, mean** | **18.6** | **13.6** | | | **1.21** |

![Scores of every game for all six agents](images/seeds_eval.png)

### What this shows

1. **No clear winner.** At epsilon 0.05 the algorithms differ by 1.1 points on
   average, while seeds of the *same* algorithm differ by about 5. Three seeds
   can't rule out a small difference either way.
2. **The loops are not caused by Double DQN.** Standard DQN with seed 3 has them
   too, in 7 of 50 games.
3. **It's the loop that matters, not the top wall.** In standard DQN's streaks,
   lost points are again often exactly 35 steps apart, but the paddle is mostly
   in the middle of the court. Each agent has its own blind spot, and the
   deterministic game replays it.
4. **Double DQN does lower the Q-values**, for each of the three seeds. That's
   what it's designed to do. On Pong it didn't turn into better scores.
5. **Run 1 was a lucky seed.** Its 17.1 is the best of all six agents.

### The weak spot can appear late in training

The same two seed-3 agents at earlier checkpoints, 50 games each, epsilon 0.05:

| Steps | Standard: mean | Standard: games with 8+ lost in a row | Double: mean | Double: games with 8+ lost in a row |
|---|---|---|---|---|
| 1.6M | 15.2 | 0 | 16.4 | 1 |
| 1.7M | 15.7 | 0 | 16.7 | 0 |
| 1.8M | 16.3 | 3 | 17.3 | 0 |
| 1.9M | 14.7 | 10 | 16.6 | 1 |
| 2.0M | 15.2 | 7 | 16.6 | 0 |

The standard agent had no such games at 1.6M and 1.7M steps, then developed them,
while its training score stayed above 19. This changes one explanation given for
run 2: a late start can't be the whole reason, because this agent started winning
early and got *more* fragile with further training. It fits the idea that the
replay buffer forgets situations a winning agent rarely meets, but that still
hasn't been tested directly.

### Next experiments

- **Test the forgetting idea:** end training at epsilon 0.05, or use a larger
  buffer, and count losing streaks again.
- **Break the determinism:** with sticky actions (the emulator sometimes repeats
  the previous action), an exact loop can't keep repeating for long.

---

## Comparing runs

Mean score at epsilon 0.05: 30 games for runs 1 and 2, 50 games for the others.
Time is training time only; runs 3 to 6 were also paused for hours, most likely
because the computer went to sleep.

| Run | Game | Change | Steps | Mean score | Final mean Q | Time |
|---|---|---|---|---|---|---|
| 1 | Pong | Standard DQN, seed 1 | 2M | 17.3 | 1.6 | 1.4 h |
| 2 | Pong | Double DQN, seed 1 | 2M | 10.5 | 1.2 | 1.7 h |
| 3 | Pong | Standard DQN, seed 2 | 2M | 11.9 | 1.3 | 1.6 h |
| 4 | Pong | Double DQN, seed 2 | 2M | 12.2 | 1.1 | 1.6 h |
| 5 | Pong | Standard DQN, seed 3 | 2M | 15.2 | 1.4 | 1.5 h |
| 6 | Pong | Double DQN, seed 3 | 2M | 16.6 | 1.4 | 1.8 h |
