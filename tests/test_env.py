import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnrl.data.graphs import Batch, make_split  # noqa: E402
from gnnrl.envs.partition_env import REWARD_SCALE, rollout  # noqa: E402
from gnnrl.models.policy import ActorCritic  # noqa: E402
from gnnrl.utils.metrics import cap_of, partition_metrics  # noqa: E402

K = 4


def test_masked_random_rollouts_never_overflow_and_rewards_match_metrics():
    recs = make_split(4, (20, 60), 7)
    torch.manual_seed(0)
    model = ActorCritic(K, "gnn", 16, 2)
    for beta, eps in [(0.0, 0.05), (1.0, 0.5)]:
        for _ in range(5):
            b = Batch(recs, torch.device("cpu"))
            assign, buf = rollout(model, b, K, eps, beta, sample=True, store=True)
            total = buf["rew"].sum(0).numpy()
            for i, r in enumerate(recs):
                a = assign[i, : r["n"]].numpy()
                assert (a >= 0).all() and (assign[i, r["n"]:] == -1).all()
                m = partition_metrics(r["edges"], a, r["n"], K, eps)
                assert m["violation"] == 0  # mask keeps every part within the cap
                loads = np.bincount(a, minlength=K)
                assert loads.max() <= cap_of(r["n"], K, eps)
                # sum of step rewards telescopes to -scale*(cut_ratio + beta*(max_load/ideal))
                want = -REWARD_SCALE * (m["cut_ratio"] + beta * (loads.max() / (r["n"] / K)))
                assert abs(total[i] - want) < 1e-3, (total[i], want)
