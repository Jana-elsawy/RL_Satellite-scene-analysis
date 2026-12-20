import numpy as np
import pytest

from rltiles.env import TileSelectionEnv
from conftest import scene_from_gains

LAM, BETA = 0.1, 0.5


def make_env(gains6, **kw):
    gains, valid = gains6
    return TileSelectionEnv([scene_from_gains(gains, valid)], lam=LAM, beta=BETA, seed=0, **kw)


def test_reset_shapes_and_masks(gains6):
    env = make_env(gains6)
    obs, info = env.reset(options={"budget": 2})
    assert obs.shape == env.observation_space.shape and env.observation_space.contains(obs)
    # tile 5 is invalid: masked; stop is always allowed
    assert info["action_mask"].tolist() == [True, True, True, True, True, False, True]
    assert env.action_space.n == 7


def test_inspect_reward_and_mask_update(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 3})
    _, r, term, trunc, info = env.step(0)
    assert r == pytest.approx(0.4 - LAM) and not term and not trunc
    assert info["action_mask"][0] is np.False_ or not info["action_mask"][0]  # inspected tiles are masked


def test_masked_and_invalid_actions_raise(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 3})
    env.step(0)
    with pytest.raises(ValueError):
        env.step(0)  # already inspected
    with pytest.raises(ValueError):
        env.step(5)  # invalid tile
    with pytest.raises(ValueError):
        env.step(99)  # out of range


def test_budget_enforced(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 2})
    env.step(0)
    _, _, term, _, _ = env.step(1)
    assert term
    with pytest.raises(RuntimeError):
        env.step(2)


def test_budget_end_applies_missed_penalty(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 2})
    env.step(0)
    _, r, term, _, info = env.step(3)  # wrong tile: g=0.05 < lam
    # (0.05 - 0.1) + penalty for missed right tiles 1 and 2: -0.5 * ((0.3-0.1) + (0.2-0.1))
    assert term and r == pytest.approx(-0.05 - 0.5 * 0.3, abs=1e-5)
    assert info["order"] == [0, 3] and info["stopped"] is False


def test_stop_ends_episode_with_penalty(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 3})
    _, r, term, _, info = env.step(env.n)
    assert term and info["stopped"] and r == pytest.approx(-0.5 * (0.3 + 0.2 + 0.1), abs=1e-5)


def test_stop_after_all_right_tiles_has_no_penalty(gains6):
    env = make_env(gains6)
    env.reset(options={"budget": 4})
    for a in (0, 1, 2):
        env.step(a)
    _, r, term, _, info = env.step(env.n)
    assert term and r == pytest.approx(0.0, abs=1e-6)
    assert info["episode_gain"] == pytest.approx(0.9, abs=1e-5)


def test_budget_from_fraction(gains6):
    env = make_env(gains6)  # 5 valid tiles
    env.reset(options={"budget_frac": 0.4})
    assert env.budget0 == 2
    env.reset(options={"budget_frac": 0.0})
    assert env.budget0 == 1  # at least one tile


def test_observation_has_no_label_information():
    """Two scenes with identical cheap features but different labels give identical observations."""
    a = scene_from_gains([0.4, 0.3, 0.2, 0.1])
    b = scene_from_gains([0.0, 0.0, 0.0, 0.9])
    env_a = TileSelectionEnv([a], seed=0)
    env_b = TileSelectionEnv([b], seed=0)
    oa, _ = env_a.reset(options={"budget": 2})
    ob, _ = env_b.reset(options={"budget": 2})
    assert np.array_equal(oa, ob)


def test_inspection_reveals_only_that_tile(gains6):
    gains, valid = gains6
    s = scene_from_gains(gains, valid, fine_frac=[0.9, 0.8, 0.7, 0.6, 0.5, 0.0])
    env = TileSelectionEnv([s], lam=LAM, beta=BETA, seed=0)
    env.reset(options={"budget": 3})
    obs, *_ = env.step(1)
    n, d = env.n, env.d
    revealed = obs[n * d + n: n * d + 2 * n]
    assert revealed[1] == pytest.approx(0.8) and revealed.sum() == pytest.approx(0.8)


def test_same_seed_same_episodes(gains6):
    gains, valid = gains6
    scenes = [scene_from_gains(gains, valid, seed=i, scene_id=f"s{i}") for i in range(4)]
    picks = []
    for _ in range(2):
        env = TileSelectionEnv(scenes, seed=7)
        seq = []
        for _ in range(5):
            env.reset()
            seq.append((env.scene.scene_id, env.budget0))
        picks.append(seq)
    assert picks[0] == picks[1]


def test_mismatched_scenes_rejected():
    with pytest.raises(ValueError):
        TileSelectionEnv([scene_from_gains([0.1, 0.2]), scene_from_gains([0.1, 0.2, 0.3])])
