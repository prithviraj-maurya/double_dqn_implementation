# DQN concepts

## 1. From the Q-table to a network

`Q(s, a)` is the total discounted reward you expect after taking action `a` in
state `s` and playing optimally from then on:

    Q(s, a) = E[ r + gamma * max_a' Q(s', a') ]        (Bellman equation)

Tabular Q-learning moves a table entry towards the right-hand side:

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]
                                   \_______ target y _______/
                                   \_____________ TD error _____________/

An 84x84x4 image has 256^28224 possible values, so a table is out. A network
`Q(s, a; w)` replaces it, and nearby states share what is learned. The update
becomes gradient descent on the squared TD error:

    L(w) = mean over batch of ( y - Q(s, a; w) )^2

The network takes only the state and outputs all actions at once, so finding the
best action takes one forward pass instead of one per action.

## 2. Why it isn't ordinary regression

It looks like supervised learning with label `y`, but two things break the usual
assumptions, and DQN's two main tricks each fix one.

**Consecutive samples are nearly identical.** SGD wants independent samples.
*Experience replay* stores transitions and trains on random old ones. It also
reuses each transition several times. This is only valid because Q-learning is
off-policy: the target uses `max_a'`, not whatever the old policy did next.

**The label depends on the network being trained.** Each update to `w` also
moves `y`, so you chase your own tail and values can blow up. A *target network*
is a frozen copy of the weights used only to compute `y`, refreshed every so often:

    y = r + gamma * max_a' Q(s', a'; w_frozen)

`y` is treated as a constant: no gradient flows through it. (That is why this is
called a "semi-gradient" method.)

## 3. Terminal states

After the last step there is no future, so `y = r`. In code, multiply the future
term by `(1 - terminated)`.

*Terminated* means the game really ended. *Truncated* means we stopped watching,
for example at a time limit; the state still had a future, so its target must
keep the future term. Mixing these up is a classic silent bug.

## 4. Exploration

Epsilon-greedy: a random action with probability epsilon, otherwise the best
known one. Epsilon starts at 1 (the network knows nothing) and falls to a small
value. It never reaches 0 in training, so the agent keeps finding new situations.

## 5. Overestimation, and Double DQN

`max` over noisy estimates is biased upwards: it picks whichever action's error
happens to be highest. Double DQN separates choosing from judging:

    a* = argmax_a' Q(s', a'; w)            online network chooses
    y  = r + gamma * Q(s', a*; w_frozen)   target network judges

In code it changes a few lines of `dqn_loss`; `double=True` switches it on.

## 6. Three versions of DQN

| | 2013 paper | CleanRL | This project |
|---|---|---|---|
| Conv layers | 16, 32 filters | 32, 64, 64 | same as CleanRL |
| Hidden layer | 256 | 512 | 512 |
| Target network | not described | every 1,000 steps | every 1,000 steps (Catch: 500) |
| Optimizer | RMSProp | Adam, 1e-4 | Adam, 1e-4 |
| Final epsilon | 0.1 | 0.01 | 0.01 |
| Replay size | 1M frames | 1M | 100k for Pong |
| Batch size | 32 | 32 | 32 |
| Training length | 10M frames | 10M steps | 2M steps for Pong |

The larger network and the target network come from DeepMind's 2015 follow-up in
Nature, "Human-level control through deep reinforcement learning". CleanRL and
most courses follow that version.

**Steps are not frames.** One agent step here is 4 emulator frames, so 2M steps
are 8M frames. Check which one is meant whenever you compare results.

Scores reported in the 2013 paper: Pong 20 on average (21 is the maximum),
Breakout 168.
