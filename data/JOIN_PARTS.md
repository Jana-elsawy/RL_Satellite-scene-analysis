# Large files stored as parts

GitHub drops slow uploads of big files, so two files in this folder are stored as 8 MB parts. Join them before use:

```bash
cat data/s2/s2_2021_median_10m.tif.part* > data/s2/s2_2021_median_10m.tif
cat data/rgb/probs.npz.part* > data/rgb/probs.npz
```

Windows (Command Prompt): `copy /b data\s2\s2_2021_median_10m.tif.part* data\s2\s2_2021_median_10m.tif`
and `copy /b data\rgb\probs.npz.part* data\rgb\probs.npz`.

The raw per-date downloads (`data/cache/`) are not stored; `scripts/download_data.py` re-creates them (about 35 minutes).
