"""Double DQN with action masking for the tile-selection environment, and a one-step REINFORCE baseline.

The Q-network is permutation-equivariant (a DeepSets design): every tile is embedded by the same MLP,
the embeddings are pooled into a window context, and each tile's Q-value is read from its embedding
plus that context. It therefore cannot memorise tile positions, works for any window content, and
needs no per-position weights. Observation layout is the environment's:
[features (n*d), inspected (n), revealed fine_frac (n), budget_left/budget0, budget0/n_valid].
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .env import TileSelectionEnv
from .scene import SceneTable, apply_scaler, fit_scaler

NEG = -1e9


def split_obs(obs: torch.Tensor, n: int, d: int):
    feats = obs[:, : n * d].reshape(-1, n, d)
    inspected = obs[:, n * d: n * d + n]
    revealed = obs[:, n * d + n: n * d + 2 * n]
    scalars = obs[:, n * d + 2 * n:]
    return feats, inspected, revealed, scalars


class TileQNet(nn.Module):
    """Q(s, a) for a in {tiles..., stop}. Masked actions get a large negative value."""

    def __init__(self, n: int, d: int, hidden: int = 64):
        super().__init__()
        self.n, self.d, self.h = n, d, hidden
        self.phi = nn.Sequential(nn.Linear(d + 2, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.psi = nn.Sequential(nn.Linear(3 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.stop = nn.Sequential(nn.Linear(2 * hidden + 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feats, insp, rev, sc = split_obs(obs, self.n, self.d)
        h = self.phi(torch.cat([feats, insp[..., None], rev[..., None]], dim=-1))  # (B, n, H)
        valid = (mask[:, : self.n] | (insp > 0.5)).float()[..., None]
        c_all = (h * valid).sum(1) / valid.sum(1).clamp(min=1.0)
        i = insp[..., None]
        c_ins = (h * i).sum(1) / i.sum(1).clamp(min=1.0)
        ctx = torch.cat([c_all, c_ins, sc], dim=-1)  # (B, 2H + 2)
        q_tile = self.psi(torch.cat([h, ctx[:, None, :].expand(-1, self.n, -1)], dim=-1))[..., 0]
        q = torch.cat([q_tile, self.stop(ctx)], dim=1)
        return q.masked_fill(~mask, NEG)


@dataclass
class DQNConfig:
    episodes: int = 2500
    hidden: int = 64
    lr: float = 1e-3
    batch: int = 128
    buffer: int = 30000
    warmup: int = 1000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_frac: float = 0.6
    target_sync: int = 400
    updates_per_step: float = 0.5
    reward_scale: float = 100.0  # per-tile gains are ~1e-3..1e-2; scaling keeps Huber loss out of its flat zone
    lam: float = 0.002
    beta: float = 0.5
    alpha: float = 1.0
    budget_fracs: tuple = (0.1, 0.25, 0.5)


class Replay:
    def __init__(self, cap: int, obs_dim: int, n_act: int):
        self.cap, self.i, self.full = cap, 0, False
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.m = np.zeros((cap, n_act), bool)
        self.m2 = np.zeros((cap, n_act), bool)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)

    def add(self, o, m, a, r, o2, m2, d):
        i = self.i
        self.o[i], self.m[i], self.a[i], self.r[i], self.o2[i], self.m2[i], self.d[i] = o, m, a, r, o2, m2, d
        self.i = (i + 1) % self.cap
        self.full |= self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, b: int, rng: np.random.Generator):
        idx = rng.integers(0, len(self), size=b)
        t = lambda x: torch.from_numpy(x[idx])  # noqa: E731
        return t(self.o), t(self.m), t(self.a), t(self.r), t(self.o2), t(self.m2), t(self.d)


def train_dqn(scenes: list[SceneTable], cfg: DQNConfig, seed: int = 0, log_every: int = 250, log=print):
    """Train on cached scene tables. `scenes` must already be feature-scaled. Returns (net, history)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env = TileSelectionEnv(scenes, budget_fracs=cfg.budget_fracs, lam=cfg.lam, alpha=cfg.alpha, beta=cfg.beta, seed=seed)
    n, d = env.n, env.d
    q = TileQNet(n, d, cfg.hidden)
    q_tgt = copy.deepcopy(q)
    opt = torch.optim.Adam(q.parameters(), lr=cfg.lr)
    buf = Replay(cfg.buffer, env.observation_space.shape[0], n + 1)
    hist, steps, upd, acc = [], 0, 0, 0.0
    decay_eps = max(int(cfg.episodes * cfg.eps_decay_frac), 1)
    rets, recs = [], []
    for ep in range(cfg.episodes):
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * ep / decay_eps)
        obs, info = env.reset()
        mask, done, ret = info["action_mask"], False, 0.0
        while not done:
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                with torch.no_grad():
                    a = int(q(torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]).argmax(1))
            obs2, r, term, trunc, info = env.step(a)
            mask2 = info["action_mask"]
            buf.add(obs, mask, a, r * cfg.reward_scale, obs2, mask2, float(term))
            obs, mask, done, ret = obs2, mask2, term or trunc, ret + r
            steps += 1
            acc += cfg.updates_per_step
            while acc >= 1.0 and len(buf) >= cfg.warmup:
                acc -= 1.0
                o, m, a_, r_, o2, m2, d_ = buf.sample(cfg.batch, rng)
                with torch.no_grad():  # Double DQN: online net picks the action, target net scores it
                    a2 = q(o2, m2).argmax(1, keepdim=True)
                    y = r_ + (1 - d_) * q_tgt(o2, m2).gather(1, a2)[:, 0]
                loss = F.smooth_l1_loss(q(o, m).gather(1, a_[:, None])[:, 0], y)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 5.0)
                opt.step()
                upd += 1
                if upd % cfg.target_sync == 0:
                    q_tgt.load_state_dict(q.state_dict())
        rets.append(ret)
        og = info["oracle_gain"]
        recs.append(info["episode_gain"] / og if og > 0 else np.nan)
        if (ep + 1) % log_every == 0:
            h = dict(episode=ep + 1, eps=round(eps, 3), mean_return=round(float(np.mean(rets[-log_every:])), 5),
                     gain_recovered=round(float(np.nanmean(recs[-log_every:])), 4), updates=upd)
            hist.append(h)
            log(f"  dqn ep {ep + 1:5d}  eps {eps:.2f}  return {h['mean_return']:+.4f}  gain/oracle {h['gain_recovered']:.3f}")
    return q, hist


class DQNPolicy:
    """Greedy policy over a trained TileQNet: (env, obs, action_mask) -> action."""

    def __init__(self, net: TileQNet):
        self.net = net.eval()

    def __call__(self, env, obs, mask):
        with torch.no_grad():
            return int(self.net(torch.from_numpy(obs)[None], torch.from_numpy(mask)[None]).argmax(1))


# ---------------------------------------------------------------------------------------------
# One-step baseline (closest to Uzkent et al.): choose the whole subset at once, no feedback.
# ---------------------------------------------------------------------------------------------
class OneStepNet(nn.Module):
    """Per-tile selection score from the tile's features and the window mean. Sees no inspection feedback."""

    def __init__(self, d: int, hidden: int = 64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, feats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:  # (B, n, d), (B, n) bool
        v = valid.float()[..., None]
        ctx = (feats * v).sum(1, keepdim=True) / v.sum(1, keepdim=True).clamp(min=1.0)
        s = self.f(torch.cat([feats, ctx.expand_as(feats)], dim=-1))[..., 0]
        return s.masked_fill(~valid, NEG)


def train_onestep(scenes: list[SceneTable], cfg: DQNConfig, seed: int = 0, iters: int = 2500, batch: int = 16,
                  lr: float = 1e-3, log_every: int = 500, log=print):
    """REINFORCE with a per-scene baseline. An episode samples k = budget tiles without replacement
    (Plackett-Luce) from the score softmax; the reward is the summed (g_i - lam) of the chosen tiles."""
    from .scene import compute_gains
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d = scenes[0].features.shape[1]
    feats = torch.from_numpy(np.stack([s.features for s in scenes]))
    valid = torch.from_numpy(np.stack([s.valid for s in scenes]))
    gain = torch.from_numpy(np.stack([compute_gains(s, cfg.alpha) for s in scenes])) - cfg.lam
    net = OneStepNet(d, cfg.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    hist = []
    for it in range(1, iters + 1):
        idx = torch.from_numpy(rng.integers(0, len(scenes), size=batch))
        frac = float(rng.choice(cfg.budget_fracs))
        s = net(feats[idx], valid[idx])
        nv = valid[idx].sum(1)
        k = int(np.clip(round(frac * float(nv.float().mean())), 1, int(nv.min())))
        logp, chosen, mask = torch.zeros(batch), torch.zeros_like(s, dtype=torch.bool), valid[idx].clone()
        for _ in range(k):
            logits = s.masked_fill(~mask, NEG)
            probs = F.softmax(logits, dim=1)
            a = torch.multinomial(probs.detach(), 1)[:, 0]
            logp = logp + F.log_softmax(logits, dim=1).gather(1, a[:, None])[:, 0]
            chosen[torch.arange(batch), a] = True
            mask = mask & ~chosen
        r = (gain[idx] * chosen).sum(1)
        adv = r - r.mean()  # variance reduction across the minibatch
        loss = -(adv.detach() * logp).mean() * cfg.reward_scale
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % log_every == 0:
            hist.append(dict(iter=it, mean_reward=round(float(r.mean()), 5)))
            log(f"  one-step it {it:5d}  mean reward {float(r.mean()):+.4f}")
    return net, hist


class OneStepPolicy:
    """Take the k highest-scoring tiles; k is the budget. Deterministic (no sampling) at evaluation."""

    def __init__(self, net: OneStepNet):
        self.net = net.eval()
        self._cache: tuple | None = None

    def __call__(self, env, obs, mask):
        key = env.scene.scene_id
        if self._cache is None or self._cache[0] != key:
            f = torch.from_numpy(env.scene.features)[None]
            v = torch.from_numpy(env.scene.valid)[None]
            with torch.no_grad():
                self._cache = (key, self.net(f, v)[0].numpy())
        s = np.where(mask[:-1], self._cache[1], -np.inf)
        return int(np.argmax(s))


def prepare_scenes(train_scenes: list[SceneTable], others: list[list[SceneTable]]):
    """Fit the feature scaler on training scenes only and apply it to all sets."""
    mean, std = fit_scaler(train_scenes)
    scaled = [apply_scaler(s, mean, std) for s in train_scenes]
    return scaled, [[apply_scaler(s, mean, std) for s in grp] for grp in others], mean, std


def config_dict(cfg: DQNConfig) -> dict:
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}
