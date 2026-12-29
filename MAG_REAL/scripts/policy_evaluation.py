"""X08 evaluation primitives. The caller must supply an independently verified simulator."""

from copy import deepcopy
import hashlib
import math
from pathlib import Path

import torch

from boot import need, sha
from ctr_full_block import _check, _atomic_json
from thesis import digest


def actor_hash(actor):
    h = hashlib.sha256()
    for name, value in sorted(actor.state_dict().items()):
        need(torch.isfinite(value).all().item(), "NONFINITE_POLICY")
        h.update(repr((name, value.shape, value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(
    agent,
    simulator,
    *,
    simulator_sha,
    action_ids,
    training_seeds,
    seeds,
    horizon,
    freeze_sha,
    directory,
    stop,
):
    """No updates, exploration noise or implicit episode boundary.

    The simulator factory constructs an independent trajectory for each seed.
    Matching content signatures bind calibration, version and action order.
    """
    import json
    import re

    need(all(re.fullmatch("[0-9a-f]{64}", s) for s in (freeze_sha, simulator_sha)), "POLICY_BINDING")
    need(
        seeds
        and training_seeds
        and set(training_seeds).isdisjoint(seeds)
        and all(type(i) is int and i >= 0 for i in (*training_seeds, *seeds))
        and len(set(seeds)) == len(seeds)
        and type(horizon) is int
        and horizon > 0,
        "TRAJECTORY_SPLIT",
    )
    need(agent.steps > 0 and len(action_ids) == len(set(action_ids)) == agent.m, "POLICY_ACTIONS")
    actor = deepcopy(agent.policy.actor).requires_grad_(False).eval()
    weight_sha = actor_hash(actor)
    context = digest(
        [
            agent.key,
            agent.steps,
            weight_sha,
            simulator_sha,
            list(action_ids),
            training_seeds,
            seeds,
            horizon,
            freeze_sha,
            sha(Path(__file__)),
        ]
    )
    root = Path(directory) / context
    root.mkdir(exist_ok=True, parents=True)
    records = []
    for seed in seeds:
        _check(stop)
        path = root / (str(seed) + ".json")
        if path.exists():
            data = json.loads(path.read_bytes())
            row = data["episode"]
            need(row["seed"] == seed and data["sha"] == digest([context, row]), "TRAJECTORY_CHANGED")
        else:
            env = simulator(seed)
            need(
                env is not agent.env
                and env.signature == simulator_sha
                and list(env.action_ids) == list(action_ids)
                and env.seed == seed,
                "SIMULATOR_BINDING",
            )
            state = agent.vector(env.reset())
            rewards = []
            for _ in range(horizon):
                _check(stop)
                action = actor(state[None])[0]
                need(
                    action.shape == (agent.m,)
                    and (action >= 0).all().item()
                    and abs(float(action.sum()) - 1) < 1.0e-5,
                    "POLICY_SIMPLEX",
                )
                state, reward, terminal, truncated = env.step(action.clone())
                need(
                    type(terminal) is type(truncated) is bool and math.isfinite(float(reward)),
                    "POLICY_TRANSITION",
                )
                state = agent.vector(state)
                rewards.append(float(reward))
                if terminal or truncated:
                    break
            need(terminal or truncated, "MISSING_EPISODE_BOUNDARY")
            row = dict(
                seed=seed,
                length=len(rewards),
                reward=math.fsum(rewards),
                discounted=math.fsum(v * agent.gamma**i for i, v in enumerate(rewards)),
                terminal=terminal,
                truncated=truncated,
            )
            _atomic_json(path, dict(episode=row, sha=digest([context, row])))
        records.append(row)
    need(actor_hash(agent.policy.actor) == actor_hash(actor) == weight_sha, "POLICY_CHANGED")
    return dict(
        binding=context,
        actor=weight_sha,
        episodes=records,
        mean_reward=math.fsum(x["reward"] for x in records) / len(records),
        mean_length=math.fsum(x["length"] for x in records) / len(records),
    )
