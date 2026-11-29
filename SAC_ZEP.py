"""Soft actor-critic for normalized unit-cell geometries."""

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def init_linear(layer):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight)
        nn.init.zeros_(layer.bias)


class Actor(nn.Module):
    def __init__(self, dimensions, hidden):
        super().__init__()
        self.encoder = nn.Linear(dimensions, hidden)
        self.trunk = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * dimensions),
        )
        self.apply(init_linear)

    def forward(self, state):
        """Squashed Gaussian policy; Haarnoja et al., arXiv:1812.05905, Appendix C."""
        mean, raw_log_std = self.trunk(self.encoder(state)).chunk(2, dim=-1)
        log_std_min, log_std_max = -10.0, 2.0
        log_std = log_std_min + (log_std_max - log_std_min) * (raw_log_std.tanh() + 1) / 2
        noise = torch.randn_like(mean)
        action = (mean + noise * log_std.exp()).tanh()
        gaussian = -0.5 * (noise.square() + math.log(2 * math.pi)) - log_std
        log_prob = (gaussian - torch.log((1 - action.square()).clamp_min(0) + 1e-6)).sum(-1, keepdim=True)
        return action, log_prob


def q_network(dimensions, hidden):
    return nn.Sequential(
        nn.Linear(hidden + dimensions, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, 1),
    )


class Critic(nn.Module):
    def __init__(self, dimensions, hidden):
        super().__init__()
        self.encoder = nn.Linear(dimensions, hidden)
        self.q1 = q_network(dimensions, hidden)
        self.q2 = q_network(dimensions, hidden)
        self.apply(init_linear)

    def forward(self, state, action):
        features = torch.cat((self.encoder(state), action), dim=-1)
        return self.q1(features), self.q2(features)


class ReplayBuffer:
    def __init__(self, dimensions=10, capacity=10_000):
        self.states = np.empty((capacity, dimensions), dtype=np.float32)
        self.actions = np.empty_like(self.states)
        self.rewards = np.empty((capacity, 1), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.not_done = np.empty_like(self.rewards)
        self.index = 0
        self.size = 0

    def add(self, state, action, reward, next_state, done):
        i = self.index
        self.states[i], self.actions[i] = state, action
        self.rewards[i], self.next_states[i], self.not_done[i] = reward, next_state, 1 - done
        self.index = (i + 1) % len(self.states)
        self.size = min(self.size + 1, len(self.states))

    def sample(self, batch_size, device):
        indices = np.random.randint(self.size, size=batch_size)
        fields = (self.states, self.actions, self.rewards, self.next_states, self.not_done)
        return tuple(torch.as_tensor(field[indices], device=device) for field in fields)


class SAC_ZEP:
    def __init__(self, *, target_entropy, dimensions=10, hidden=64, device="cpu"):
        self.device = device
        self.target_entropy = target_entropy
        self.actor = Actor(dimensions, hidden).to(device)
        self.critic = Critic(dimensions, hidden).to(device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(0.1), device=device, requires_grad=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=1e-3)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=1e-4, betas=(0.5, 0.999))

    @torch.no_grad()
    def sample_action(self, state):
        tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        action, _ = self.actor(tensor)
        return action.cpu().numpy()

    def update(self, replay_buffer, step):
        state, action, reward, next_state, not_done = replay_buffer.sample(128, self.device)
        alpha = self.log_alpha.exp()
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_state)
            q1, q2 = self.target(next_state, next_action)
            target = reward + 0.99 * not_done * (torch.minimum(q1, q2) - alpha * next_log_prob)

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        if step % 2 == 0:
            policy_action, log_prob = self.actor(state)
            q1, q2 = self.critic(state, policy_action)
            actor_loss = (alpha.detach() * log_prob - torch.minimum(q1, q2)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            alpha_loss = (alpha * (-log_prob - self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            self.soft_update(self.target.q1, self.critic.q1, 0.01)
            self.soft_update(self.target.q2, self.critic.q2, 0.01)
            self.soft_update(self.target.encoder, self.critic.encoder, 0.05)

    @staticmethod
    @torch.no_grad()
    def soft_update(target, source, rate):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.lerp_(param, rate)
