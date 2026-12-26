"""Time this machine and estimate how long DQN training will take on it.

    python scripts/benchmark.py

Uses a stand-in network of the same size and a plain emulator.
"""

import os
import time

import ale_py
import cv2
import gymnasium as gym
import torch
from torch import nn

gym.register_envs(ale_py)

BATCH = 32
TRAIN_EVERY = 4  # one gradient step per 4 environment steps


def ms_per_call(fn, n, warmup=20):
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - start) / n * 1000


def time_device(device):
    """Return (ms to pick one action, ms for one gradient step)."""
    layers, channels = [], 4
    for filters, kernel, stride in [(32, 8, 4), (64, 4, 2), (64, 3, 1)]:
        layers += [nn.Conv2d(channels, filters, kernel, stride), nn.ReLU()]
        channels = filters
    net = nn.Sequential(*layers, nn.Flatten(), nn.LazyLinear(512), nn.ReLU(), nn.LazyLinear(6))
    net(torch.zeros(1, 4, 84, 84))  # lets the lazy layers work out their sizes
    net = net.to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    one = torch.randint(0, 256, (1, 4, 84, 84), dtype=torch.uint8)
    batch = torch.randint(0, 256, (BATCH, 4, 84, 84), dtype=torch.uint8)

    @torch.no_grad()
    def act():
        net(one.to(device).float() / 255).argmax().item()

    def train():
        with torch.no_grad():  # stands in for the target-network pass
            net(batch.to(device).float() / 255)
        loss = net(batch.to(device).float() / 255).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss.item()  # wait for the GPU to finish, so the timing is honest

    return ms_per_call(act, 300), ms_per_call(train, 100)


env = gym.make("ALE/Pong-v5", obs_type="grayscale", frameskip=4)
env.reset(seed=0)


def env_step():
    obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
    cv2.resize(obs, (84, 84), interpolation=cv2.INTER_AREA)
    if terminated or truncated:
        env.reset()


ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"torch {torch.__version__} | {os.cpu_count()} CPU cores | {ram_gb:.0f} GB RAM")
env_ms = ms_per_call(env_step, 1000)
print(f"environment step: {env_ms:.2f} ms\n")

devices = ["cpu"]
if torch.backends.mps.is_available():
    devices.append("mps")
if torch.cuda.is_available():
    devices.append("cuda")

print("device | act ms | train ms | steps/s | Pong 2M steps | Breakout 10M steps")
for name in devices:
    act_ms, train_ms = time_device(torch.device(name))
    step_ms = env_ms + act_ms + train_ms / TRAIN_EVERY
    hours = lambda steps: steps * step_ms / 1000 / 3600
    print(f"{name:6} | {act_ms:6.2f} | {train_ms:8.2f} | {1000 / step_ms:7.0f} | {hours(2e6):11.1f} h | {hours(1e7):16.1f} h")
print("\nRough estimate: it leaves out replay-buffer sampling and logging.")
print("Pong's 100k replay buffer needs about 5.6 GB of RAM.")
