"""Engineering controls using the pinned upstream class on constructed transitions."""

from pathlib import Path
import tempfile
import sys
import torch as T
import numpy as np
from study_inventory import CODE
from x08_response import fit, windows, calibration
from online_ddpg import Online
from policy_evaluation import actor_hash


def run(folder):
    assert (CODE / "x08_response.py").is_file()
    stop = lambda: False
    T.set_num_threads(1)
    data = np.array([(j // 2, j % 2, j % 4, int(j % 4 >= 2)) for j in range(400)], dtype=np.int64)
    cfg = dict(
        history=2,
        epochs=4,
        batch=16,
        seed=17,
        lr=0.01,
        architecture=dict(
            user_latent_dim=8,
            item_latent_dim=8,
            enc_dim=8,
            attn_n_head=2,
            transformer_d_forward=16,
            transformer_n_layer=1,
            state_hidden_dims=[16],
            dropout_rate=0.0,
        ),
    )
    limits = dict(bins=10, max_ece=0.1, min_coverage=0.8)
    a, ids, n, info = windows(data, 2, stop)
    assert info["eligible"] == [316, 40] and a[0][0].tolist() == [1, 1, 0, 1, 0, 3, 1]
    result = calibration(np.array([0.1, 0.9]), np.array([0, 1]), 0.5, limits)
    assert abs(result["ece"] - 0.1) < 1e-10 and abs(result["brier"] - 0.01) < 1e-10
    report, env = fit(data, folder, cfg, limits, stop, max_bytes=2**29)
    assert report["suitable"], report
    changed = data.copy()
    changed[320:, 3] = 1 - changed[320:, 3]
    failed, bad = fit(changed, folder, cfg, limits, stop, max_bytes=2**29)
    assert failed["weights"] == report["weights"] and not failed["suitable"]
    try:
        bad(0)
    except RuntimeError as err:
        assert "CALIBRATION_FAILED" in str(err)
    else:
        raise AssertionError
    print("PASS pinned KRMBUserResponse, global ties, held-out ECE/Brier, flipped calibration denied")

    def agent():
        return Online(env(10), 24, len(ids), 32, 4, 10, sigma=0.1, theta=0.15, gamma=0.99, tau=0.005)

    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "agent.pt"
        trained = agent()
        trained.run(8, stop, path, 8)
        resumed = agent()
        resumed.restore(path)
        for obj in (trained, resumed):
            obj.run(51, stop, path, 51)
        assert trained.episodes == 1 and trained.env.t == 1
        assert actor_hash(trained.policy.actor) == actor_hash(resumed.policy.actor)
        assert all(T.equal(a, b) for a, b in zip(trained.buffer, resumed.buffer, strict=True))
    print("PASS DDPG replay and actor identical across restart at 8 and terminal at 50")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
