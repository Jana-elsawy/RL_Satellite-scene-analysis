import numpy as np
import pytest

from rltiles.scene import SceneTable

G_TOTAL = 10000.0


def scene_from_gains(gains, valid=None, d=3, seed=0, fine_frac=None, scene_id="s"):
    """Synthetic scene whose normalised gains equal `gains` exactly (alpha irrelevant: dfp = 0)."""
    gains = np.asarray(gains, dtype=np.float32)
    n = len(gains)
    valid = np.ones(n, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    rng = np.random.default_rng(seed)
    feats = rng.normal(size=(n, d)).astype(np.float32)
    feats[~valid] = 0.0
    target = np.where(valid, G_TOTAL / valid.sum(), 0.0).astype(np.float32)
    return SceneTable(
        scene_id=scene_id, grid=(1, n), features=feats,
        dtp=(gains * G_TOTAL).astype(np.float32), dfp=np.zeros(n, dtype=np.float32),
        target_px=target, fine_frac=np.full(n, 0.5, np.float32) if fine_frac is None else np.asarray(fine_frac, np.float32),
        valid=valid, feature_names=tuple(f"f{i}" for i in range(d)),
    )


@pytest.fixture
def gains6():
    # tiles 0..4 valid, tile 5 invalid; with lam = 0.1 the "right" tiles are 0, 1, 2
    return [0.4, 0.3, 0.2, 0.05, 0.0, 0.01], [True, True, True, True, True, False]
