"""Small tile-selection MDP with known rewards: value iteration and tabular Q-learning.

State = bitmask of inspected tiles (2^n states). Action i inspects tile i; action n stops.
Rewards match env.py: inspecting tile i gives g_i - lam; stopping, or using the last unit of budget,
adds the missed-tile penalty -beta * sum_{uninspected, g_i > lam} (g_i - lam). Transitions are
deterministic and gamma = 1.

Because the gains are fixed numbers, the optimum is "take the best tiles", whatever the order.
The tests check value iteration against that closed form.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ToyMDP:
    gains: np.ndarray
    lam: float
    beta: float
    budget: int
    next_state: np.ndarray  # (S, A) int
    reward: np.ndarray  # (S, A) float
    ends: np.ndarray  # (S, A) bool: transition ends the episode
    valid: np.ndarray  # (S, A) bool: action allowed in the state
    terminal: np.ndarray  # (S,) bool: no action possible

    @property
    def n_states(self) -> int:
        return self.next_state.shape[0]

    @property
    def n_actions(self) -> int:
        return self.next_state.shape[1]


def build_toy_mdp(gains, lam: float = 0.05, beta: float = 0.5, budget: int = 3) -> ToyMDP:
    g = np.asarray(gains, dtype=np.float64)
    n = len(g)
    S, A = 1 << n, n + 1
    nxt = np.zeros((S, A), dtype=np.int64)
    rew = np.zeros((S, A))
    ends = np.zeros((S, A), dtype=bool)
    valid = np.zeros((S, A), dtype=bool)
    terminal = np.zeros(S, dtype=bool)
    right = g > lam

    def penalty(mask: int) -> float:
        return -beta * sum(g[i] - lam for i in range(n) if right[i] and not (mask >> i) & 1)

    for s in range(S):
        count = bin(s).count("1")
        if count >= budget:
            terminal[s] = True
            continue
        for i in range(n):
            if (s >> i) & 1:
                continue
            t = s | (1 << i)
            nxt[s, i], valid[s, i] = t, True
            rew[s, i] = g[i] - lam
            if count + 1 >= budget:
                rew[s, i] += penalty(t)
                ends[s, i] = True
        nxt[s, n], valid[s, n], ends[s, n] = s, True, True
        rew[s, n] = penalty(s)
    return ToyMDP(g, lam, beta, budget, nxt, rew, ends, valid, terminal)


def value_iteration(mdp: ToyMDP, tol: float = 1e-10, max_iter: int = 1000):
    """Returns (V, Q, greedy_policy, iterations)."""
    V = np.zeros(mdp.n_states)
    for it in range(1, max_iter + 1):
        cont = np.where(mdp.ends, 0.0, V[mdp.next_state])
        Q = np.where(mdp.valid, mdp.reward + cont, -np.inf)
        newV = np.where(mdp.terminal, 0.0, Q.max(axis=1))
        delta = np.max(np.abs(newV - V))
        V = newV
        if delta < tol:
            break
    policy = np.where(mdp.terminal, -1, Q.argmax(axis=1))
    return V, Q, policy, it


def closed_form_optimum(gains, lam: float, beta: float, budget: int) -> float:
    """Optimal return from the empty state: best min(budget, #right) tiles, penalty on the rest."""
    g = np.sort(np.asarray(gains, dtype=np.float64)[np.asarray(gains) > lam] - lam)[::-1]
    k = min(budget, len(g))
    return float(g[:k].sum() - beta * g[k:].sum())


def q_learning(mdp: ToyMDP, episodes: int = 20000, lr: float = 0.5, eps_start: float = 1.0,
               eps_end: float = 0.05, seed: int = 0):
    """Tabular Q-learning from the empty state. Returns (Q, episode_returns)."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((mdp.n_states, mdp.n_actions))
    Q[~mdp.valid] = -np.inf
    returns = np.zeros(episodes)
    for ep in range(episodes):
        eps = eps_end + (eps_start - eps_end) * max(0.0, 1 - ep / (0.8 * episodes))
        s, total = 0, 0.0
        while not mdp.terminal[s]:
            ok = np.flatnonzero(mdp.valid[s])
            a = int(rng.choice(ok)) if rng.random() < eps else int(ok[np.argmax(Q[s, ok])])
            r, s2, end = mdp.reward[s, a], mdp.next_state[s, a], mdp.ends[s, a]
            target = r if end else r + np.max(np.where(mdp.valid[s2], Q[s2], -np.inf))
            Q[s, a] += lr * (target - Q[s, a])
            total += r
            s = s2
            if end:
                break
        returns[ep] = total
    return Q, returns


def greedy_return(mdp: ToyMDP, Q: np.ndarray) -> float:
    s, total = 0, 0.0
    while not mdp.terminal[s]:
        ok = np.flatnonzero(mdp.valid[s])
        a = int(ok[np.argmax(Q[s, ok])])
        total += mdp.reward[s, a]
        if mdp.ends[s, a]:
            break
        s = mdp.next_state[s, a]
    return float(total)
