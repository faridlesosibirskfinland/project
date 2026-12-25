"""DDPG training primitives. Episode end is mandatory, never guessed from a file boundary."""

from copy import deepcopy
import torch as T
from torch import nn
from boot import need


def bellman(reward, done, next_score, gamma):
    need(
        done.dtype == T.bool
        and reward.shape == done.shape == next_score.shape
        and 0 <= gamma <= 1,
        "TERMINALS",
    )
    return reward + gamma * T.where(done, T.zeros_like(reward), next_score)


def update_targets(target, online, tau):
    need(0 < tau <= 1, "TAU")
    with T.no_grad():
        for q, p in zip(target.parameters(), online.parameters(), strict=True):
            q.lerp_(p, tau)


class DDPG:
    def __init__(self, n, m, seed):
        with T.random.fork_rng(devices=[]):
            T.default_generator.manual_seed(seed)
            self.actor = nn.Sequential(
                nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, m), nn.Softmax(1)
            )
            self.critic = nn.Sequential(
                nn.Linear(n + m, 64), nn.ReLU(), nn.Linear(64, 1)
            )
        self.ta = deepcopy(self.actor).requires_grad_(False)
        self.tc = deepcopy(self.critic).requires_grad_(False)
        self.oa = T.optim.Adam(self.actor.parameters(), lr=1.0e-4)
        self.oc = T.optim.Adam(self.critic.parameters(), lr=1.0e-3)

    def step(self, state, action, reward, nxt, done, gamma=0.99, tau=0.005):
        need(
            state.shape == nxt.shape
            and len(state) == len(action) == len(reward)
            and reward.ndim == 1,
            "BATCH",
        )
        need(all(T.isfinite(z).all() for z in (state, action, reward, nxt)), "FINITE")
        with T.no_grad():
            future = self.tc(T.cat([nxt, self.ta(nxt)], 1)).flatten()
            y = bellman(reward, done, future, gamma)
        self.oc.zero_grad()
        loss = nn.functional.mse_loss(
            self.critic(T.cat([state, action], 1)).flatten(), y
        )
        loss.backward()
        self.oc.step()
        self.critic.requires_grad_(False)
        try:
            self.oa.zero_grad()
            objective = -self.critic(T.cat([state, self.actor(state)], 1)).mean()
            objective.backward()
            self.oa.step()
        finally:
            self.critic.requires_grad_(True)
        update_targets(self.ta, self.actor, tau)
        update_targets(self.tc, self.critic, tau)
        return y
