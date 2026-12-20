import numpy as np
import pytest

from rltiles.baselines import (OraclePolicy, RandomPolicy, RidgeGainRanker, evaluate, feature_rank_policy,
                               rollout)
from rltiles.env import TileSelectionEnv
from rltiles.toy import (build_toy_mdp, closed_form_optimum, greedy_return, q_learning, value_iteration)
from conftest import G_TOTAL, scene_from_gains

LAM, BETA = 0.1, 0.5


def test_oracle_budget_limited(gains6):
    gains, valid = gains6
    env = TileSelectionEnv([scene_from_gains(gains, valid)], lam=LAM, beta=BETA, seed=0)
    out = rollout(env, OraclePolicy(), budget=2)
    assert out["order"] == [0, 1] and out["gain"] == pytest.approx(0.7, abs=1e-5)


def test_oracle_stops_when_nothing_beats_cost(gains6):
    gains, valid = gains6
    env = TileSelectionEnv([scene_from_gains(gains, valid)], lam=LAM, beta=BETA, seed=0)
    out = rollout(env, OraclePolicy(), budget=5)
    assert out["stopped"] and out["order"] == [0, 1, 2]
    assert out["return"] == pytest.approx(0.3 + 0.2 + 0.1, abs=1e-5)  # no missed-tile penalty


def test_random_policy_is_reproducible_and_valid(gains6):
    gains, valid = gains6
    orders = []
    for _ in range(2):
        env = TileSelectionEnv([scene_from_gains(gains, valid)], lam=LAM, beta=BETA, seed=0)
        orders.append(rollout(env, RandomPolicy(seed=3), budget=4)["order"])
    assert orders[0] == orders[1] and 5 not in orders[0]  # never picks the invalid tile


def test_feature_rank_policy_picks_best_feature(gains6):
    gains, valid = gains6
    s = scene_from_gains(gains, valid)
    s.features[:, 1] = [0.1, 0.9, 0.3, 0.8, 0.2, 0.0]
    env = TileSelectionEnv([s], lam=LAM, beta=BETA, seed=0)
    out = rollout(env, feature_rank_policy("f1"), budget=2)
    assert out["order"] == [1, 3]


def test_ridge_ranker_recovers_linear_gain():
    rng = np.random.default_rng(0)
    n = 40
    scenes = []
    for i in range(6):
        s = scene_from_gains(np.zeros(n), seed=i, scene_id=f"s{i}")
        x = s.features
        g = 0.02 * x[:, 0] - 0.01 * x[:, 1] + 0.03
        s.dtp = (g * G_TOTAL).astype(np.float32)
        scenes.append(s)
    ranker = RidgeGainRanker(l2=1e-6).fit(scenes)
    s = scenes[0]
    true_g = 0.02 * s.features[:, 0] - 0.01 * s.features[:, 1] + 0.03
    assert np.corrcoef(ranker.scores(s), true_g)[0, 1] > 0.999
    env = TileSelectionEnv(scenes, lam=0.0, beta=0.0, seed=0)
    out = rollout(env, ranker.policy(), scene_index=0, budget=10)
    assert out["gain"] == pytest.approx(out["oracle_gain"], rel=1e-3)


def test_evaluate_returns_recovered_fraction(gains6):
    gains, valid = gains6
    env = TileSelectionEnv([scene_from_gains(gains, valid)], lam=LAM, beta=BETA, seed=0)
    res = evaluate(env, OraclePolicy(), n_episodes=3, budget_frac=0.6)
    assert res["mean_gain_recovered"] == pytest.approx(1.0)


GAINS9 = [0.5, 0.4, 0.3, 0.2, 0.1, 0.06, 0.04, 0.02, 0.01]


@pytest.mark.parametrize("budget,beta", [(3, 0.5), (3, 0.0), (2, 1.0), (8, 0.5)])
def test_value_iteration_matches_closed_form(budget, beta):
    mdp = build_toy_mdp(GAINS9, lam=0.05, beta=beta, budget=budget)
    V, Q, pi, iters = value_iteration(mdp)
    assert V[0] == pytest.approx(closed_form_optimum(GAINS9, 0.05, beta, budget), abs=1e-9)
    assert iters < 50


def test_known_optimum_value():
    # budget 3, lam 0.05, beta 0.5: top-3 sum 1.05, missed right tiles 0.21 -> 1.05 - 0.105
    assert closed_form_optimum(GAINS9, 0.05, 0.5, 3) == pytest.approx(0.945)


def test_optimal_policy_takes_best_tiles_in_any_order():
    mdp = build_toy_mdp(GAINS9, lam=0.05, beta=0.5, budget=3)
    V, Q, pi, _ = value_iteration(mdp)
    s, picked = 0, []
    while not mdp.terminal[s]:
        a = int(pi[s])
        if a == len(GAINS9):
            break
        picked.append(a)
        s = mdp.next_state[s, a]
    assert sorted(picked) == [0, 1, 2]


def test_optimal_policy_stops_when_no_tile_is_worth_it():
    mdp = build_toy_mdp(GAINS9, lam=0.05, beta=0.5, budget=8)
    V, Q, pi, _ = value_iteration(mdp)
    s = 0
    for _ in range(6):
        s = mdp.next_state[s, int(pi[s])]
    assert int(pi[s]) == len(GAINS9)  # six right tiles taken, the rest are not worth the cost


def test_q_learning_reaches_the_optimum():
    mdp = build_toy_mdp(GAINS9, lam=0.05, beta=0.5, budget=3)
    V, *_ = value_iteration(mdp)
    Q, returns = q_learning(mdp, episodes=20000, seed=0)
    assert greedy_return(mdp, Q) == pytest.approx(V[0], abs=1e-6)
    assert returns[-2000:].mean() > returns[:2000].mean()  # it improved with experience
