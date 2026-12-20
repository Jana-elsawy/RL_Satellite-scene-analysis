"""Uploading your own image: what is accepted, what is refused with a clear message, and one full run of the
saved models and agents on a small synthetic image."""
from pathlib import Path

import numpy as np
import pytest

from rltiles.upload import UploadError, band_of, read_upload

Image = pytest.importorskip("PIL.Image")
ROOT = Path(__file__).resolve().parent.parent
BANDS = ("B02", "B03", "B04", "B08", "B11")


def fake(h=320, w=384, seed=0):
    return np.random.default_rng(seed).integers(300, 4000, size=(5, h, w), dtype=np.uint16)


def band_files(tmp_path, bands, half_b11=False):
    files = {}
    for k, b in enumerate(BANDS):
        a = bands[k][::2, ::2] if (half_b11 and b == "B11") else bands[k]
        name = f"T36RUU_20210105_{b}_10m.tif"
        Image.fromarray(np.ascontiguousarray(a)).save(tmp_path / name)
        files[name] = tmp_path / name
    return files


def test_band_code_from_file_name():
    assert band_of("T36RUU_20210105T083341_B02_10m.jp2") == "B02"
    assert band_of("scene-b8.tif") == "B08" and band_of("x_B11_20m.tiff") == "B11"
    assert band_of("T36RUU_B8A_20m.jp2") is None and band_of("photo.tif") is None
    assert band_of("B02_B03.tif") is None


def test_npz_is_cropped_to_whole_tiles(tmp_path):
    np.savez(tmp_path / "a.npz", bands=fake(330, 400))
    bands, _ = read_upload({"a.npz": tmp_path / "a.npz"})
    assert bands.shape == (5, 320, 384) and bands.dtype == np.uint16


def test_five_band_files_with_b11_at_20_m(tmp_path):
    src = fake()
    bands, _ = read_upload(band_files(tmp_path, src, half_b11=True))
    assert bands.shape == (5, 320, 384)
    assert np.array_equal(bands[:4], src[:4])  # the 10 m bands arrive unchanged
    assert abs(float(bands[4].mean()) - float(src[4].mean())) < 100


def test_large_image_is_cropped_to_the_centre(tmp_path):
    np.savez_compressed(tmp_path / "big.npz", bands=fake(1700, 1600))
    bands, _ = read_upload({"big.npz": tmp_path / "big.npz"})
    assert bands.shape == (5, 1536, 1536)


def test_offset_is_subtracted_but_no_data_stays_zero(tmp_path):
    src = fake()
    src[:, :10, :10] = 0
    src[:, 20, 20] = 500  # below the offset: stays valid
    np.savez(tmp_path / "a.npz", bands=src)
    bands, _ = read_upload({"a.npz": tmp_path / "a.npz"}, subtract_offset=True)
    assert bands[0, 0, 0] == 0 and bands[0, 20, 20] == 1 and bands[0, 30, 30] == max(int(src[0, 30, 30]) - 1000, 1)


@pytest.mark.parametrize("case", ["jpg", "missing", "rgb8", "shape", "small"])
def test_bad_uploads_are_refused(tmp_path, case):
    if case == "jpg":
        Image.new("RGB", (512, 512)).save(tmp_path / "photo.jpg")
        files = {"photo.jpg": tmp_path / "photo.jpg"}
    elif case == "missing":
        files = dict(list(band_files(tmp_path, fake()).items())[:4])
    else:
        a = {"rgb8": np.full((5, 320, 320), 120, np.uint16), "shape": fake()[:3], "small": fake(128, 128)}[case]
        np.savez(tmp_path / "a.npz", bands=a)
        files = {"a.npz": tmp_path / "a.npz"}
    with pytest.raises(UploadError):
        read_upload(files)


def test_models_and_agent_run_on_an_uploaded_image():
    pytest.importorskip("torch")
    from rltiles.scene import apply_scaler, split_into_windows
    from rltiles.seg_infer import load_unet
    from rltiles.upload import analyse, select
    from run import load_policies

    models = ROOT / "models"
    coarse, fine = load_unet(models / "coarse_unet.pt"), load_unet(models / "fine_unet.pt")
    job = analyse(fake(), *coarse, *fine)
    sc = np.load(models / "scaler.npz")
    windows = [apply_scaler(w, sc["mean"], sc["std"]) for w in split_into_windows(job["scene"], 8, min_valid=4)]
    assert job["grid"] == (5, 6) and not job["scene"].dtp.any() and not job["scene"].target_px.any()
    policies = load_policies(models, len(job["scene"].feature_names), 64)
    policies.pop("oracle")
    out = select(job, windows, policies, 0.25, lam=0.002, beta=0.5, alpha=1.0)
    for name, r in out.items():
        assert r["selected"].shape == (30,) and r["selected"].sum() <= 8, name
        assert 0.0 <= r["changes_captured"] <= 1.0, name
