import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rltiles.baselines import OraclePolicy, rollout  # noqa: E402
from rltiles.dqn import (DQNConfig, DQNPolicy, OneStepNet, OneStepPolicy, TileQNet, train_dqn,  # noqa: E402
                         train_onestep)
from rltiles.env import TileSelectionEnv  # noqa: E402
from conftest import scene_from_gains  # noqa: E402


def _scenes(n_scenes=6, n=12, d=4):
    out = []
    for s in range(n_scenes):
        rng = np.random.default_rng(s)
        x = rng.normal(size=(n, d)).astype(np.float32)
        g = np.clip(0.02 * x[:, 0] + 0.03, 0, None)  # gain is a function of feature 0
        sc = scene_from_gains(g, d=d, seed=s, scene_id=f"s{s}")
        sc.features = x
        out.append(sc)
    return out


def test_qnet_shapes_and_masking():
    net = TileQNet(n=6, d=3, hidden=8)
    obs = torch.randn(5, 6 * 3 + 2 * 6 + 2)
    obs[:, 18:30] = 0
    mask = torch.ones(5, 7, dtype=torch.bool)
    mask[:, 2] = False
    q = net(obs, mask)
    assert q.shape == (5, 7) and (q[:, 2] < -1e8).all() and (q[:, [0, 1, 3]] > -1e8).all()


def test_qnet_is_permutation_equivariant():
    torch.manual_seed(0)
    n, d = 6, 3
    net = TileQNet(n, d, 8).eval()
    feats = torch.randn(1, n, d)
    insp = torch.tensor([[1.0, 0, 0, 1, 0, 0]])
    rev = torch.rand(1, n) * insp
    sc = torch.tensor([[0.5, 0.4]])
    mask = torch.cat([insp < 0.5, torch.tensor([[True]])], 1)
    perm = torch.tensor([3, 1, 5, 0, 2, 4])

    def obs(p):
        return torch.cat([feats[:, p].reshape(1, -1), insp[:, p], rev[:, p], sc], 1)

    q1 = net(obs(torch.arange(n)), mask)[:, :n]
    mask_p = torch.cat([(insp[:, perm] < 0.5), torch.tensor([[True]])], 1)
    q2 = net(obs(perm), mask_p)[:, :n]
    assert torch.allclose(q1[:, perm][mask[:, :n][:, perm]], q2[mask_p[:, :n]], atol=1e-5)


def test_dqn_learns_a_simple_gain_function():
    scenes = _scenes()
    cfg = DQNConfig(episodes=400, hidden=32, warmup=200, buffer=8000, lam=0.005, budget_fracs=(0.25,))
    net, hist = train_dqn(scenes, cfg, seed=0, log_every=400, log=lambda *_: None)
    env = TileSelectionEnv(scenes, lam=cfg.lam, beta=cfg.beta, seed=0)
    got = [rollout(env, DQNPolicy(net), scene_index=i, budget_frac=0.25) for i in range(len(scenes))]
    orc = [rollout(env, OraclePolicy(), scene_index=i, budget_frac=0.25) for i in range(len(scenes))]
    assert np.mean([g["gain"] for g in got]) >= 0.6 * np.mean([o["gain"] for o in orc])


def test_dqn_is_reproducible():
    scenes = _scenes(3)
    cfg = DQNConfig(episodes=40, hidden=8, warmup=50, buffer=2000)
    a, _ = train_dqn(scenes, cfg, seed=5, log_every=1000, log=lambda *_: None)
    b, _ = train_dqn(scenes, cfg, seed=5, log_every=1000, log=lambda *_: None)
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_onestep_policy_respects_mask_and_budget():
    scenes = _scenes()
    net, _ = train_onestep(scenes, DQNConfig(hidden=8), seed=0, iters=30, batch=4, log_every=1000, log=lambda *_: None)
    env = TileSelectionEnv(scenes, lam=0.005, beta=0.5, seed=0)
    out = rollout(env, OneStepPolicy(net), scene_index=0, budget=4)
    assert len(out["order"]) == 4 and len(set(out["order"])) == 4
