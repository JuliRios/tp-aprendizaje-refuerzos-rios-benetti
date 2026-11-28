"""El evaluador por lotes reproduce exactamente protocolo.evaluar.evaluate."""

import numpy as np
import pandas as pd
import pytest
import torch

import tprl  # noqa: F401
from protocolo.baselines import GroupPosteriorPolicy
from protocolo.datos import load_test, load_train, num_items, split_by_user
from protocolo.evaluar import evaluate
from protocolo.simulador import SessionConfig
from tprl.batch_eval import SingleSessionAdapter, evaluate_batch
from tprl.dt import DecisionTransformer, DTPolicy


class BatchedGroupPosterior:
    """group_posterior expuesto por lotes (una instancia por sesión)."""

    def __init__(self, train, n):
        self.train, self.n = train, n
        self.base = GroupPosteriorPolicy(train, n)

    def reset_batch(self, groups, horizon):
        self.groups = list(groups)

    def scores_batch(self, items, ratings):
        out = []
        for g, it, r in zip(self.groups, items, ratings):
            self.base.reset(g, 20)
            out.append(self.base.scores(it, r))
        return np.stack(out)


@pytest.fixture(scope="module")
def data():
    n = num_items("netflix")
    train, val = split_by_user(load_train("netflix"))
    return n, train, val, load_test("netflix")[::40]


@pytest.mark.parametrize("warmup,visible", [(0, True), (0, False), (5, False)])
def test_group_posterior_identical(data, warmup, visible):
    n, train, _, test = data
    cfg = SessionConfig(20, warmup, visible)
    a = evaluate(GroupPosteriorPolicy(train, n), test, n, cfg, seeds=(0, 1))
    b = evaluate_batch(BatchedGroupPosterior(train, n), test, n, cfg, seeds=(0, 1))
    pd.testing.assert_frame_equal(a, b)


def test_dt_policy_identical_on_val(data):
    n, _, val, _ = data
    torch.manual_seed(0)
    model = DecisionTransformer(n, 20, d_model=32, n_layers=1, n_heads=2).eval()
    cfg = SessionConfig(20, 5, False)
    users = val[::50]
    a = evaluate(SingleSessionAdapter(DTPolicy(model, 80)), users, n, cfg, seeds=(0,))
    b = evaluate_batch(DTPolicy(model, 80), users, n, cfg, seeds=(0,))
    pd.testing.assert_frame_equal(a, b, atol=1e-6)
