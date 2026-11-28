import numpy as np
import torch

import tprl  # noqa: F401
from tprl.common import prev_ratings, seen_before_mask
from tprl.dt import DecisionTransformer, DTPolicy, dt_loss

N_ITEMS, T = 50, 20


def _batch(B=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    items = torch.stack([torch.randperm(N_ITEMS, generator=g)[:T] for _ in range(B)])
    ratings = torch.randint(1, 6, (B, T), generator=g).float()
    rtg = ratings.flip(1).cumsum(1).flip(1)
    groups = torch.randint(0, 9, (B,), generator=g)
    return {"items": items, "ratings": ratings, "rtg": rtg, "groups": groups}


def test_prediction_at_t_ignores_current_and_future_tokens():
    torch.manual_seed(0)
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=2, n_heads=2).eval()
    b = _batch()
    state = prev_ratings(b["ratings"])
    for t in (0, 7, 19):
        base = model(b["rtg"], b["items"], state, b["groups"])[:, t]
        items2 = b["items"].clone()
        items2[:, t:] = torch.randint(0, N_ITEMS, items2[:, t:].shape)   # a_t y futuro
        rtg2 = b["rtg"].clone()
        rtg2[:, t + 1:] = torch.randn(rtg2[:, t + 1:].shape) * 50          # R̂ futuros
        state2 = state.clone()
        state2[:, t + 1:] = torch.randint(1, 6, state2[:, t + 1:].shape).float()  # estados futuros
        out = model(rtg2, items2, state2, b["groups"])[:, t]
        assert torch.allclose(base, out, atol=1e-5), f"fuga en t={t}"


def test_prediction_depends_on_past():
    torch.manual_seed(0)
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=2, n_heads=2).eval()
    b = _batch()
    state = prev_ratings(b["ratings"])
    base = model(b["rtg"], b["items"], state, b["groups"])[:, 7]
    items2 = b["items"].clone()
    items2[:, 3] = (items2[:, 3] + 1) % N_ITEMS
    out = model(b["rtg"], items2, state, b["groups"])[:, 7]
    assert not torch.allclose(base, out)


def test_state_at_t_does_not_include_r_t():
    r = torch.tensor([[4.0, 2.0, 5.0, 3.0]])
    assert prev_ratings(r).tolist() == [[0.0, 4.0, 2.0, 5.0]]


def test_seen_before_mask_example():
    m = seen_before_mask(torch.tensor([[17, 302, 45]]), 400)[0]
    assert m[0].sum() == 0
    assert m[1].nonzero().flatten().tolist() == [17]
    assert m[2].nonzero().flatten().tolist() == [17, 302]


def test_loss_finite_with_masking():
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=1, n_heads=2)
    b = _batch()
    assert torch.isfinite(dt_loss(model, b, b["groups"]))


def test_policy_matches_full_sequence_forward():
    """Las logits que da la política en el paso t coinciden con las del forward de entrenamiento."""
    torch.manual_seed(0)
    model = DecisionTransformer(N_ITEMS, T, d_model=32, n_layers=2, n_heads=2).eval()
    b = _batch(B=3)
    target = 70.0
    ratings = b["ratings"]
    rtg = target - (ratings.cumsum(1) - ratings)
    full = model(rtg, b["items"], prev_ratings(ratings), b["groups"])
    pol = DTPolicy(model, target)
    pol.reset_batch([int(g) if g < 8 else None for g in b["groups"]], T)
    for t in (0, 5, 19):
        s = pol.scores_batch(b["items"][:, :t].numpy(), ratings[:, :t].numpy())
        np.testing.assert_allclose(s, full[:, t].detach().numpy(), atol=1e-4)
