"""Deterministic one-state environment with an analytic return. No simulator qualification."""

import sys
import tempfile
from pathlib import Path
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "MAG_REAL/scripts"), str(root / "MAG_Handoff/app")]
from online_ddpg import Online, T
from policy_evaluation import evaluate, digest


class Environment:
    action_ids = [2, 3]
    signature = digest("fixture")

    def __init__(self, seed):
        self.seed = seed

    def reset(self):
        self.i = 0
        return [1.0]

    def step(self, action):
        self.i += 1
        return [1.0], float(self.i), self.i == 3, False

    def state_dict(self):
        return dict(i=self.i)


class Test(unittest.TestCase):
    def test_return(self):
        T.set_num_threads(1)
        agent = Online(Environment(1), 1, 2, 10, 2, 1, sigma=0.1, theta=0.1, gamma=0.5, tau=0.01)
        with tempfile.TemporaryDirectory() as work:
            agent.run(6, lambda: False, Path(work) / "agent.pt", 3)
            args = dict(
                simulator_sha=Environment.signature,
                action_ids=[2, 3],
                training_seeds=[1],
                seeds=[2, 3],
                horizon=3,
                freeze_sha=digest("frozen"),
                directory=work,
                stop=lambda: False,
            )
            result = evaluate(agent, Environment, **args)
            self.assertEqual((result["mean_reward"], result["mean_length"]), (6, 3))
            self.assertEqual(result["episodes"][0]["discounted"], 2.75)
            self.assertEqual(result, evaluate(agent, None, **args))
            for bad in (dict(seeds=[1, 3]), dict(horizon=2), dict(action_ids=[3, 2])):
                with self.assertRaises(RuntimeError):
                    evaluate(agent, Environment, **dict(args, **bad))
            (Path(work) / result["binding"] / "2.json").write_text('{"episode":{"seed":2},"sha":"bad"}')
            with self.assertRaisesRegex(RuntimeError, "TRAJECTORY_CHANGED"):
                evaluate(agent, Environment, **args)


if __name__ == "__main__":
    unittest.main()
