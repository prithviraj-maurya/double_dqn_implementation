"""Acting and learning: epsilon-greedy, TD targets, and the DQN / Double DQN loss."""

import torch
import torch.nn.functional as F


def linear_schedule(start, end, duration, step):
    """Go from start (at step 0) to end (at step=duration) in a line, then stay at end."""
    fraction = min(float(step) / duration, 1.0)
    return start + fraction * (end - start)


@torch.no_grad()
def select_action(q_net, obs, epsilon, n_actions, rng, device):
    """Epsilon-greedy. obs is ONE observation: a (4, 84, 84) uint8 numpy array.

    rng is a numpy Generator: rng.random(), rng.integers(n).
    Returns the index of the chosen action.
    """
    if rng.random() < epsilon:
        return rng.integers(n_actions)
    else:
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            q_values = q_net(obs_tensor)
        return q_values.argmax().item()


def td_target(rewards, terminated, next_q_values, gamma):
    """The value we want Q(s, a) to move towards.

        y = r                                 if the episode terminated
        y = r + gamma * max_a' Q(s', a')      otherwise

    rewards, terminated: (B,)    next_q_values: (B, n_actions)    returns: (B,)

    For Double DQN, next_q_values has shape (B, 1): the value of the one action
    the online network chose. The max over a single column is that value.
    """
    return rewards + gamma * next_q_values.max(dim=1).values * (1 - terminated)


def dqn_loss(q_net, target_net, batch, gamma, double=False):
    """Return (loss, mean Q-value of the actions taken). Both are scalar tensors.

    loss = mean over the batch of ( y - Q(s, a) )^2

    double=False: the target network both chooses and scores the next action.
    double=True:  the online network chooses it, the target network scores it.
    """
    with torch.no_grad():
        if double:
            # Online net chooses the next action; target net evaluates it.
            next_actions = q_net(batch.next_obs).argmax(dim=1, keepdim=True)
            next_q_values = target_net(batch.next_obs).gather(
                dim=1, index=next_actions
            )
            y = td_target(batch.rewards, batch.terminated, next_q_values, gamma)
        else:
            y = td_target(
                batch.rewards,
                batch.terminated,
                target_net(batch.next_obs),
                gamma,
            )
    q_values = q_net(batch.obs).gather(dim=1, index=batch.actions.unsqueeze(1)).squeeze(1)
    loss = F.mse_loss(q_values, y)
    mean_q_value = q_values.mean()
    return loss, mean_q_value


def sync_target(q_net, target_net):
    """Copy every weight of q_net into target_net."""
    target_net.load_state_dict(q_net.state_dict())
