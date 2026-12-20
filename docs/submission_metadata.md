# Submission: image build, test, push and metadata

Follows `Untitled document (1).pdf` (GitHub Container Registry, kind `web`) and `project-submission (1).pdf`
(Docker Hub, `dsai402-2627-<team-name>:final`). The two PDFs name different registries: confirm which one your
instructor wants. The image is the same either way; only the tag and the login differ.

## Requirements and where the project meets them

| Rule | How |
|---|---|
| `docker run <image>` with no arguments, keeps running | `ENTRYPOINT ["python", "/app/src/web_app.py"]`: an HTTP server, one port (8000), bound to `0.0.0.0`, no login |
| Serving within 120 s, health path returns 200 | `/healthz` answers as soon as Python is up (10-22 s measured), also while the models load; the page shows the loading stage |
| CPU only, 4 cores, 8 GB | CPU torch build; the two U-Net predictions are computed at image build time, so start-up is loading, not computing; well under 2 GB of RAM |
| Reads only `/data`, tolerates it empty | uses `/data/study_area.npz` if present, otherwise the baked-in study area (shown in the page footer) |
| Writes only to `/out` (and `/tmp`) | the web demo writes nothing (the batch evaluation, `--entrypoint python ... run.py`, writes its results to `/out`); all caches redirected to `/tmp` |
| Read-only root, non-root, no network | user `runner` (uid 10001); `HOME`, `MPLCONFIGDIR`, `TORCH_HOME` etc. point to `/tmp`; nothing is downloaded |
| Weights and data baked in, pinned versions, fixed seed | `models/` and `assets/` copied to `/app`; `requirements-docker.txt` pins every package; seed 0 |
| Image contains code, weights, README | `src/`, `scripts/`, `tests/`, `models/`, `README.md`, `docs/` |
| Under about 5 GB, linux/amd64 | slim base plus CPU torch, 1.79 GB measured |
| (batch kind only) exits 0 and `/out` not empty | not applicable to the web kind; the batch evaluation in the same image does both |

## Build and test (needs a working Docker engine)

```bash
python scripts/pack_data.py                    # creates assets/study_area.npz (needs data/ from the earlier steps)
mkdir -p sample_data sample_out && chmod 777 sample_out
docker build --platform linux/amd64 -t ghcr.io/<github-user-lowercase>/proj-gNN:submission .
# the graders' web test (rules, section 6): detached, port on 127.0.0.1 only, read-only root, 4 CPUs, 8 GB
docker run --rm -d --name webtest -p 127.0.0.1:8000:8000 \
  --read-only --tmpfs /tmp:rw,size=2g,exec,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --memory 8g --cpus 4 \
  -v "$PWD/sample_data":/data:ro -v "$PWD/sample_out":/out:rw \
  ghcr.io/<github-user-lowercase>/proj-gNN:submission
curl -fsS http://127.0.0.1:8000/healthz         # {"status": "ok", ...}; repeat until it answers (it must within 120 s)
docker stop webtest                             # then open http://127.0.0.1:8000 in a browser while it runs
```

Expected: `/healthz` answers with HTTP 200 within a few seconds; `/` is the demo page; `/api/status` says `"ready": true`
once the models are loaded (about 40 s on a free machine, several minutes if the host is out of memory). The same
code run as a batch job gives `docs/results/` (see the README); the demo's numbers match it to within 0.00001 F1 for every
policy except Random (see the README for why).

## Build and test on GitHub Actions (no local Docker needed)

The development PC had a very slow, unstable connection, so the image is built and tested on GitHub's runners with
`.github/workflows/build-image.yml`:

- It runs on every pull request into `main`, builds the image, starts it with the graders' web flags (read-only root,
  all capabilities dropped, 4 CPUs, 8 GB, non-root, port on 127.0.0.1), waits for `/healthz` (fails after 120 s), checks the page,
  the layers and that the demo's F1 matches `docs/results/results.csv`, then runs the batch evaluation from the same image
  (`--entrypoint`) and diffs its `results.csv`. The batch output is uploaded as an artifact ("container-test-output").
- Manual run: Actions > build-image > Run workflow. Enter your group id (lowercase, e.g. `g07`). Tick **push** to also
  push `ghcr.io/<owner>/proj-<group>:submission`. It logs in with the repository secret `GHCR_TOKEN` if you created one
  (a classic token with only `write:packages`), otherwise with the workflow's own token. A manual run needs the workflow
  to exist on `main`, so merge the pull request first.
- After a push: set the package to **Private**, add the teaching account with **Read** (Package settings, Manage access),
  note the `sha256` digest the push prints, and fill in the metadata form below.

## Push from your own machine (image owner only; never put the token in Git)

```bash
# token: classic, scope write:packages only (https://github.com/settings/tokens/new?scopes=write:packages)
cat ~/ghcr_token.txt | docker login ghcr.io -u <github-user> --password-stdin
docker push ghcr.io/<github-user-lowercase>/proj-gNN:submission     # note the sha256 digest it prints
```

Then keep the package **Private**, add the teaching account with the **Read** role (Package settings, Manage
access), re-pull by digest and run the test again. Docker Hub variant: tag `<user>/dsai402-2627-<team-name>:final`,
repository private, three instructors added as read collaborators.

## Metadata form (fill the bracketed items)

| Field | Answer |
|---|---|
| Group number | 25 (g25) |
| Team members (name, ID) | Jana Mahmoud Fouad, 202301597; Soha Essam, 202300335 |
| Project title | RL-Based Intelligent Region Selection for Efficient Satellite Image Analysis (tile selection for Sentinel-2 mapping over Greater Cairo) |
| Image owner | Docker Hub: janaelsawy; GitHub: Jana-elsawy |
| Full image name | Docker Hub: janaelsawy/dsai402-2627-rl-based-intelligent-region-selection-for-efficient-satellite-image-analysis:final (GitHub registry variant: ghcr.io/jana-elsawy/proj-g25:submission) |
| Digest | [sha256:... printed by docker push] |
| Project kind | web |
| Port / Health path / Login | 8000 / `/healthz` / none |
| GPU needed | no |
| Expected runtime | The server answers `/healthz` within 10-22 s of `docker run` on the development PC (1 s on a GitHub Actions runner, where the demo was fully loaded after 3 s). The demo page is fully loaded after about 40 s on a free 4-core machine (42 s and 94 s measured in Docker Desktop on the development PC); if the host is out of memory it can take several minutes (470 s measured with under 1 GB of free RAM), and the page shows its loading stage meanwhile. After that every click answers in well under a second. |
| `batch-net` justification | n/a (the web demo needs no outside network; everything is baked in) |
| Hardware used for training | local Windows 10 PC, 4 CPU cores, no GPU: coarse U-Net 13 min, fine U-Net 32 min, agents about 5 min per seed (5 seeds), front-page RGB models and agent about 35 min, data download about 35 min |
| What to look at, and what lands in /out | Open `http://localhost:8000`: upload any colour picture seen from above, tick what to look for, choose DQN or Greedy and a budget, and read the percentages and charts. `http://localhost:8000/research` shows the held-out test area of the Greater Cairo / Giza study area (186 tiles, 76 km²), the tiles a chosen policy sends to the expensive fine U-Net, the merged built-up map, and how eight policies (random, NDBI, low NDVI, coarse-model uncertainty, ridge ranker, one-step REINFORCE, the project's Double DQN, an oracle) score at the same budget against the coarse-only and fine-everywhere references. Nothing is written to `/out` by the web demo (the batch evaluation in the same image, `--entrypoint python ... /app/src/run.py`, writes `summary.md`, `metrics.json`, `results.csv`, figures and `selected_tiles_dqn_25pct.csv` there). Headline: fine everywhere gains +0.038 F1 over coarse only; the DQN recovers 13/30/51 % of that gap but is not better than the uncertainty heuristic. |
| What to try | 1. On the front page upload a satellite-view picture and say how much ground it shows. 2. Switch DQN/Greedy, move the budget slider and tick "Show the parts we looked at closely". 3. On `/research`, leave "Double DQN" at 25 % and switch the map layer to "Merged map", then compare it with "Greedy" and "Random". 4. `/upload` takes five Sentinel-2 band files. |
