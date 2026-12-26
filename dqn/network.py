"""The convolutional Q-network."""

import torch
from torch import nn


class QNetwork(nn.Module):
    """Maps a stack of 4 frames to one Q-value per action.

    layer      filters/units  kernel  stride  output shape
    input                                     4 x 84 x 84
    conv 1     32             8       4       32 x 20 x 20
    conv 2     64             4       2       64 x 9 x 9
    conv 3     64             3       1       64 x 7 x 7
    flatten                                   3136
    linear 1   512                            512
    linear 2   n_actions                      n_actions

    Convolution output size = (in - kernel) // stride + 1.
    ReLU after every layer except the last.
    """

    def __init__(self, n_actions):
        super().__init__()
        self.n_actions = n_actions
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(3136, 512)
        self.linear2 = nn.Linear(512, n_actions)
        self.relu = nn.ReLU()

    def forward(self, obs):
        """obs: (B, 4, 84, 84) uint8 -> (B, n_actions) float32."""
        obs = obs.float() / 255.0
        x = self.relu(self.conv1(obs))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.flatten(x)
        x = self.relu(self.linear1(x))
        x = self.linear2(x)
        return x
