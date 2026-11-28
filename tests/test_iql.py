import numpy as np
import torch

import tprl  # noqa: F401
from tprl.iql import IQL, IQLPolicy, expectile_loss, iql_losses

N_ITEMS, T = 40, 20


def _batch(B=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    items = torch.stack([torch.randperm(N_ITEMS, generator=g)[:T] for _ in range(B)])
    ratings = torch.randint(1, 6, (B, T), generator=g).float()
    return {"items": items, "ratings": ratings, "groups": torch.randint(0, 9, (B,), generator=g)}


def test_expectile_matches_guide_example():
    """Con Q = 1, 2, 3, 10 el expectil de la guía (τ=0,9) es ≈ 8."""
    q = torch.tensor([1.0, 2.0, 3.0, 10.0])
    for tau, expected in [(0.5, 4.0), (0.9, 8.0)]:
        v = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.05)
        for _ in range(3000):
            opt.zero_grad()
            expectile_loss(q - v, tau).backward()
            opt.step()
        assert abs(v.item() - expected) < 0.1, (tau, v.item())


def test_each_loss_only_updates_its_network():
    torch.manual_seed(0)
    model = IQL(N_ITEMS, d=16)
    b = _batch()
    losses, _ = iql_losses(model, b, b["groups"], gamma=0.9, tau=0.7, beta=3.0)
    owners = {"v": model.v, "q": model.q, "pi": model.pi}
    for name, loss in losses.items():
        model.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        for other, net in owners.items():
            has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
            assert has_grad == (other == name), f"L_{name} llega a {other}"
        assert all(p.grad is None for p in model.q_target.parameters())


def test_terminal_step_does_not_bootstrap():
    """Con γ > 0, cambiar V(s_T) no cambia L_Q: el último paso no bootstrapea."""
    torch.manual_seed(0)
    model = IQL(N_ITEMS, d=16)
    b = _batch()
    l1, _ = iql_losses(model, b, b["groups"], 0.9, 0.7, 3.0)
    original_v = model.v.forward

    def v_with_huge_final_state(*args):
        out = original_v(*args).clone()
        out[:, -1] = 1e6        # V(s_T) absurdo: si se bootstrapeara en el último paso, L_Q explotaría
        return out

    model.v.forward = v_with_huge_final_state
    l2, _ = iql_losses(model, b, b["groups"], 0.9, 0.7, 3.0)
    assert torch.allclose(l1["q"], l2["q"], atol=1e-6)


def test_encoder_is_causal():
    """El estado h_t no depende de (a_t, r_t) ni de lo posterior."""
    torch.manual_seed(0)
    model = IQL(N_ITEMS, d=16).eval()
    b = _batch()
    h = model.pi.enc(b["items"], b["ratings"], b["groups"])
    items2, ratings2 = b["items"].clone(), b["ratings"].clone()
    items2[:, 7:] = (items2[:, 7:] + 3) % N_ITEMS
    ratings2[:, 7:] = 6 - ratings2[:, 7:]
    h2 = model.pi.enc(items2, ratings2, b["groups"])
    assert torch.allclose(h[:, :8], h2[:, :8], atol=1e-6)   # h_0..h_7 ven sólo a_<7
    assert not torch.allclose(h[:, 8], h2[:, 8])


def test_policy_scores_shape():
    model = IQL(N_ITEMS, d=16)
    for mode in ("pi", "q"):
        pol = IQLPolicy(model, mode)
        pol.reset_batch([0, None, 3], 20)
        s = pol.scores_batch(np.zeros((3, 0), dtype=np.int64), np.zeros((3, 0)))
        assert s.shape == (3, N_ITEMS)
        s = pol.scores_batch(np.array([[1, 2], [3, 4], [5, 6]]), np.array([[5.0, 1.0]] * 3))
        assert s.shape == (3, N_ITEMS) and np.isfinite(s).all()
