"""DDPG control loop. Environment must accept continuous simplex actions and own its RNG."""

import torch as T
import hashlib, io
from pathlib import Path
from policy_core import DDPG
from heldout import checkpoint
from boot import need, sha


class Online:
    def __init__(self, env, n, m, capacity, batch, seed, *, sigma, theta, gamma, tau):
        need(
            0 < batch <= capacity
            and n > 0
            and m > 1
            and 0 <= gamma <= 1
            and 0 < theta <= 1
            and sigma >= 0
            and 0 < tau <= 1,
            "PARAMS",
        )
        self.key = (
            sha(Path(__file__)),
            sha(Path(__file__).with_name("policy_core.py")),
            env.signature,
            n,
            m,
            capacity,
            batch,
            seed,
            sigma,
            theta,
            gamma,
            tau,
        )
        self.env = env
        self.policy = DDPG(n, m, seed)
        self.rng = T.Generator().manual_seed(seed)
        self.n = n
        self.m = m
        self.cap = capacity
        self.batch = batch
        self.sigma = sigma
        self.theta = theta
        self.gamma = gamma
        self.tau = tau
        self.state = None
        self.steps = 0
        self.episodes = 0
        self.noise = T.zeros(m)
        self.buffer = [
            T.zeros(capacity, n),
            T.zeros(capacity, m),
            T.zeros(capacity),
            T.zeros(capacity, n),
            T.zeros(capacity, dtype=T.bool),
        ]
        self.objects = {
            k: getattr(self.policy, k)
            for k in ("actor", "critic", "ta", "tc", "oa", "oc")
        }

    def vector(self, x):
        a = T.as_tensor(x, dtype=T.float32).clone()
        need(a.shape == (self.n,) and T.isfinite(a).all(), "INVALID_STATE")
        return a

    def run(self, total, stop, path, interval):
        need(interval > 0 and total >= self.steps, "STEPS")
        while self.steps < total:
            if stop():
                self.save(path)
                raise InterruptedError
            if self.state is None:
                self.state = self.vector(self.env.reset())
                self.noise.zero_()
            self.noise.mul_(1 - self.theta).add_(
                self.sigma * T.randn(self.m, generator=self.rng)
            )
            with T.no_grad():
                logits = self.policy.actor[:-1](self.state[None])[0]
                action = T.softmax(logits + self.noise, dim=0)
            nxt, reward, terminal, truncated = self.env.step(action.clone())
            need(
                type(terminal) is bool
                and type(truncated) is bool
                and T.isfinite(T.tensor(float(reward))),
                "TRANSITION",
            )
            nxt = self.vector(nxt)
            for field, val in zip(
                self.buffer,
                (self.state, action, float(reward), nxt, terminal),
                strict=True,
            ):
                field[self.steps % self.cap] = val
            self.steps += 1
            if self.steps >= self.batch:
                ids = T.randint(
                    min(self.cap, self.steps), (self.batch,), generator=self.rng
                )
                y = self.policy.step(
                    *(x[ids] for x in self.buffer), gamma=self.gamma, tau=self.tau
                )
                need(
                    T.isfinite(y).all()
                    and all(
                        T.isfinite(p).all()
                        for obj in (self.policy.actor, self.policy.critic)
                        for p in obj.parameters()
                    ),
                    "UPDATE_NAN",
                )
            self.state = nxt
            if terminal or truncated:
                self.episodes += 1
                self.state = None
            if self.steps % interval == 0 or self.steps == total:
                self.save(path)

    def save(self, path):
        checkpoint(
            path,
            dict(
                key=self.key,
                steps=self.steps,
                episodes=self.episodes,
                rng=self.rng.get_state(),
                noise=self.noise,
                state=self.state,
                buffer=self.buffer,
                env=self.env.state_dict(),
                weights={k: v.state_dict() for k, v in self.objects.items()},
            ),
        )

    def restore(self, path):
        raw = Path(path).read_bytes()
        need(
            self.steps == 0 and raw[:32] == hashlib.sha256(raw[32:]).digest(),
            "SNAPSHOT",
        )
        d = T.load(io.BytesIO(raw[32:]), weights_only=True, map_location="cpu")
        need(d["key"] == self.key, "DIFFERENT_ENVIRONMENT")
        for k, o in self.objects.items():
            o.load_state_dict(d["weights"][k])
        self.rng.set_state(d["rng"])
        self.env.load_state_dict(d["env"])
        for k in ("steps", "episodes", "noise", "state", "buffer"):
            setattr(self, k, d[k])
