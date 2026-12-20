# RL tile selection for satellite segmentation: project understanding report

Written 2026-12-17 from the files in this folder. No code, data, models or results existed at the time of writing.

Labels used throughout:

- **[Doc]**: stated in the project files.
- **[Computed]**: calculated from `RL-project.geojson`.
- **[Inferred]**: my reasoning or outside knowledge; verify before relying on it.
- **[Rec]**: recommendation.

## Bottom line

We are building a budgeted tile-selection system for land-cover mapping. A cheap coarse segmentation covers a whole area, and an RL agent then picks which tiles get a more expensive, higher-resolution re-analysis. The target class is built-up area first, and the study area is the polygon in the GeoJSON.

The methodology is coherent and honestly framed, but there are four problems:

1. Neither PDF mentions the GeoJSON or Cairo. The polygon is a single scene, while the method assumes many scenes split by geography.
2. The efficiency premise is weak for this area. The polygon is only about 3.8 million pixels at 10 m, so a full scan is probably cheap.
3. The reward makes tile gains independent of inspection order, so RL has to earn its place over a supervised "predict the gain, take the top k" baseline.
4. The water class may be nearly absent in this polygon.

## Sources

The first version of this report was written before the two submission-rule PDFs were in the folder, so it guessed which PDF was the "submission". The files are:

| File | Treated as |
|---|---|
| `RL-Based Satellite Region Selection (2).pdf` | Original proposal (mentor signature dated 16/10/2026) |
| `Methodology and Pipeline RL Tile Selection for Satellite Segmentation.pdf` | Later update of the proposal |
| `RL-project.geojson` | Study area |
| `1912.03966v2.pdf` | Uzkent et al. 2020 (abstract read, method sections skimmed) |
| `project-submission (1).pdf` | Course rules: Docker image, Moodle PDF, presentation, mentor comment |
| `Untitled document (1).pdf` | Course rules: how the container is graded (registry, kinds, resource limits) |

## A–B. Overview, objectives, and how the documents differ

**[Doc]** The problem is that running an expensive CV model on every tile of a large image wastes compute. The goal is to keep detection or segmentation quality while processing fewer tiles. RL is meant to learn the allocation under a budget. Labels are used only for rewards and evaluation, never as agent input. The proposals commit to reporting honestly if simple baselines win.

| | Original proposal | Update |
|---|---|---|
| Task | Object detection (vehicles/ships), segmentation as an extension | Binary land-cover segmentation, built-up first, then water/vegetation/bare |
| Data | xView (primary), DOTA (alternative), very high resolution | Sentinel-2 2021 + ESA WorldCover 2021, 10 m |
| CV model | Pretrained detector | Two U-Nets we train: light coarse, stronger fine (pretrained encoder) |
| Action | Select a tile or skip it | Pick one uninspected tile or stop (masked) |
| Reward | Qualitative | `(ΔTP − α·ΔFP)/G − λ`, plus a penalty β for missed right tiles |
| RL | Value iteration, Q-learning, DQN, PPO | Same, with Double DQN + masking and MaskablePPO |
| Deliverable | FastAPI, Streamlit, Docker, tests | Not mentioned (not removed) |
| Baselines | Full scan, random, rule-based | Adds index ranking, classifier ranking, one-step policy, coarse-only |

The direction changed from detection on very high resolution data to segmentation on 10 m data. The update does not say why, and the mentor agreed to the original version.

## C. Study area (GeoJSON)

**[Computed]** The file has one Feature with empty properties and a single `Polygon`. It has one ring of 5 points, closed, so 4 distinct vertices. It has no `crs` member, so by RFC 7946 it is WGS84 (EPSG:4326) with `[lon, lat]` order. The winding is counter-clockwise, which is correct.

| Quantity | Value |
|---|---|
| Bounding box | lon 30.9135–31.2157 °E, lat 29.9655–30.1970 °N |
| Centroid | 31.050 °E, 30.073 °N |
| Projection | UTM zone 36N (EPSG:32636) |
| Area | about 377.6 km² (ellipsoid-corrected) |
| Edges | 28.3, 16.0, 21.8, 21.2 km |
| Shape | Convex parallelogram, long axis roughly WSW to ENE |
| Bbox in UTM | 29.6 × 25.2 km (744 km²), so the polygon fills only 51% of its box |
| Pixels at 10 m | about 3.78 million |
| 64×64 px tiles (640 m) | 921 with centre inside the polygon |
| Sentinel-2 tiles | 36RTU and 36RUU |

![Study area](study_area.png)

The 100 km line at E = 300 km cuts through the polygon, so its western tip (about 1.3 km wide) lies only in tile 36RTU. A faithful raster needs both tiles mosaicked, or you accept a cropped sliver. Both tiles are in the same UTM zone, so no reprojection is needed. The tile IDs come from my own UTM arithmetic, so confirm them against a STAC search.

**[Inferred, not overlaid on a basemap]** The centroid sits in Greater Cairo, west of the Nile. The OpenStreetMap view at the centroid shows the Cairo/Giza region, but the polygon was not overlaid. It probably covers Giza, the plateau edge, desert fringe to the west and some irrigated land. Water turned out to be a small class (see the measured data check below), which matters because water is a listed target class.

### Data check after the download (2026-12-17) [Measured]

`scripts/download_data.py` produced a 10 m grid of 3072 × 2688 px (EPSG:32636) with a Sentinel-2 median composite and WorldCover 2021 on the same grid. The composite uses 7 of 8 selected 2021 dates (median 7 clear observations per pixel). 2,574 pixels (0.07% of the polygon) have no clear observation on any date.

WorldCover classes inside the polygon:

| Class | Share | Area |
|---|---|---|
| Built-up | 33.8% | 127.7 km² |
| Bare / sparse vegetation | 30.3% | 114.2 km² |
| Cropland | 23.2% | 87.4 km² |
| Tree cover | 7.0% | 26.3 km² |
| Shrubland | 2.4% | 9.0 km² |
| Grassland | 2.3% | 8.5 km² |
| Permanent water | 1.0% | 3.9 km² |
| Herbaceous wetland | 0.1% | 0.5 km² |

The Nile crosses the north-east corner, but water is about 1% of the polygon, so a water policy would have little signal. Built-up and bare/sparse vegetation are the two big, easily confused classes.

Mean spectral indices by WorldCover class (composite, inside the polygon):

| Class | NDVI | NDBI | NDWI | BSI |
|---|---|---|---|---|
| Cropland | 0.55 | −0.19 | −0.53 | −0.11 |
| Built-up | 0.16 | 0.04 | −0.25 | 0.11 |
| Bare / sparse | 0.08 | 0.09 | −0.21 | 0.17 |
| Water | −0.26 | 0.01 | 0.38 | −0.05 |

NDBI is higher on bare soil than on built-up land here, so NDBI alone would rank the wrong tiles for built-up. This supports using a learned model, and treating an NDBI-ranking baseline as weak for this area.

### How to build the raster for this exact area [Rec]

1. Run a STAC search with `intersects = polygon` for 2021 Sentinel-2 L2A. Planetary Computer, AWS Earth Search, Copernicus Data Space or Earth Engine can all serve this. Filter by cloud cover and use the SCL band for masking.
2. Read windows in EPSG:32636 over the bounding box, resample B11 from 20 m to 10 m, mosaic the two tiles, then set pixels outside the polygon to nodata. Keep that mask, because tiles outside the polygon must not become actions.
3. Fetch ESA WorldCover 2021. It is distributed in 3°×3° tiles on a geographic grid, and lat 30°N splits the polygon, so expect two tiles (N27E030 and N30E030, naming from memory, verify). Reproject to the same 10 m UTM grid with nearest-neighbour resampling.
4. Choose between a median composite of cloud-free dates and a single date. WorldCover is itself a multi-temporal product.

## D. What we're building

**Simple version.** Imagine a huge satellite picture with a cheap blurry map and an expensive sharp map. The sharp map costs a lot, so we can only make it for some squares. An RL agent looks at the blurry map and learns which squares gain the most from the sharp version. We then stitch sharp squares into the blurry background to get a final map of, say, where the buildings are.

**Technical version.**

- **Input:** a Sentinel-2 raster clipped to the polygon.
- **Pipeline:**
  - Cut the raster into 64×64 tiles with a 16 px margin.
  - Run a light U-Net on 4× downsampled data (40 m) for every tile.
  - Build per-tile cheap features: row/col, index mean and spread, coarse prediction and confidence, inspected flag.
  - The policy picks a tile, the fine U-Net runs on it, and the result is added to the state.
  - Repeat until the budget is spent or the agent stops, then merge.
- **Output:** a full binary map for the target class plus the inspection order.
- **Training:** the environment reads cached out-of-fold predictions, and rewards come from WorldCover.

**Consistency with the intended workflow:** the update confirms the eight steps, and the sensor assumption is Sentinel-2. Not yet decided: the episode/scene definition, the exact cost model, and the target class set.

## E. Imagery and spectral indices

The update specifies Sentinel-2 L2A at 10 m. B2, B3, B4 and B8 are native 10 m. B11 (SWIR) is 20 m, so every index that uses it relies on resampled data.

| Index | Bands | Measures | Fit here |
|---|---|---|---|
| NDVI | B8, B4 | Vegetation | Good for the Nile-valley fields vs desert |
| NDWI (McFeeters) | B3, B8 | Open water | Weak against built-up; may matter little if there is little water |
| MNDWI | B3, B11 | Water, better suppression of built-up | Preferable to NDWI |
| NDBI | B11, B8 | Built-up | Confuses with bare soil; the update says so too. In a desert-edge city I'd expect it to be a weak lone classifier |
| BSI | B11, B4, B8, B2 | Bare soil | Useful as a counter-signal to NDBI |

**[Rec] Where to use them:**

- **RL state features:** yes, as per-tile mean and standard deviation, computed from the 40 m data. This is the cheapest use and the documented one.
- **Fine U-Net input channels:** treat as an ablation. A CNN can already learn band ratios, so the gain is likely small.
- **Preprocessing:** cloud masking should use SCL, not an index.
- **Never as labels.**

## F. RL formulation

### Approach A: tile selection (documented)

| | |
|---|---|
| State | Per-tile cheap features, inspected flags, fine results so far, remaining budget |
| Action | Choose an uninspected tile, or stop |
| Reward | `(ΔTP − α·ΔFP)/G − λ`, with a penalty `−β(g−λ)` for each right tile missed at episode end |
| Transition | Tile processed, result added, budget −1 |
| Episode | One scene, ends on stop or exhausted budget |
| Training | Cached predictions, several budgets (10/25/50%), one policy per class |
| Evaluation | Held-out areas, equal-budget baselines, at least 5 seeds |

### Approach B: adaptive index/feature selection

- **State:** features computed so far.
- **Action:** which index or band to compute next.
- **Reward:** classification gain minus feature cost.
- **Problem:** indices are a few arithmetic operations on bands already loaded, so their cost is negligible. The real cost would be reading B11 over a network, and that is not part of the documented design.
- **Better alternative:** this is a cascade or active-feature-acquisition problem, where a supervised cascade usually beats RL.
- **Verdict:** A is better justified, documented and feasible. For B, run a supervised feature ablation instead.

### Two observations on the reward

1. **β is a recall weight.** Return = Σ_selected(g−λ) − βΣ_missed(g−λ). Rearranged, right tiles are weighted (1+β) against wrong-tile losses, plus a constant. This is a legitimate knob, but it adds no new information.
2. **Gains don't depend on order.** Each `g_i` is a fixed number computed from cached predictions. So the best static policy is simply the top-k tiles by `g_i`, and the real problem is predicting `g_i` from cheap features. That is supervised learning. Sequential RL can only win if inspecting a tile reveals something about other tiles. An example is the coarse model being systematically wrong in this scene, so the agent should re-rank similar-looking tiles.

RL here selects regions. It does not classify pixels; the U-Nets do that.

## G. Computer vision component

- **Task:** binary segmentation per target class, trained against WorldCover, which is a map product rather than hand annotation.
- **Coarse model:** a small U-Net on 16×16 inputs (40 m), or a per-pixel gradient-boosted model as a simpler alternative to try.
- **Fine model:** U-Net with a ResNet encoder (segmentation_models_pytorch and TorchGeo are the practical stack). ImageNet weights adapt poorly to 10 bands. Sentinel-2-pretrained encoders (SSL4EO-S12, SatlasPretrain, Prithvi) exist but their current availability is unverified. Start with ResNet-18/34 and test one EO-pretrained alternative.
- **Label quality:** global accuracy is roughly the mid-70s percent per the product's validation (verify in its documentation), so scores measure agreement with WorldCover. Keep a small visually checked subset.
- **Alternatives:** Dynamic World is also derived from Sentinel-2, so it has a circularity risk. Google Open Buildings and OSM buildings could serve as a built-up cross-check.

## H. Architecture

```mermaid
flowchart TD
  subgraph P1[1. Data preparation, offline]
    A1[GeoJSON area] --> A2[Sentinel-2 + WorldCover<br/>clip, align at 10 m] --> A3[Tile and split<br/>64 px, spatial folds]
  end
  subgraph P2[2. Training, offline then frozen]
    B1[Two U-Nets<br/>coarse 40 m, fine 10 m] --> B2[Cached predictions<br/>out-of-fold, per tile] --> B3[RL agent training<br/>DQN, PPO, masked]
  end
  subgraph P3[3. Inference on a new area, no labels]
    C1[Coarse pass<br/>all tiles] --> C2{Policy<br/>tile or stop}
    C2 -->|select tile| C3[Fine U-Net<br/>selected tiles]
    C3 -->|result and remaining budget| C2
    C2 -->|stop or budget used| C4[Merged map<br/>fine + coarse]
  end
  subgraph P4[4. Service and evaluation]
    D1[FastAPI] --- D2[Streamlit viewer] --- D3[Evaluation<br/>baselines, 5+ seeds]
  end
  P1 --> P2 --> P3 --> P4
```

Stage 3 never sees labels, and stage 2 only touches them to compute rewards.

## I. Data acquisition plan [Rec]

1. **Verify first:** count WorldCover classes in the polygon and visually check a sample against imagery.
2. **Sentinel-2:** L2A 2021, tiles 36RTU/36RUU, SCL cloud masking, optional dry-season median composite.
3. **Labels:** WorldCover 2021 on the same grid.
4. **More scenes:** a single 378 km² polygon cannot support train, validation and test splits for RL. Use other arid-region or Egyptian areas for training and keep the Cairo polygon as the held-out geographic test and demo. If the mentor requires it as the only area, split it into spatial blocks and accept low statistical power.

## J. Scientific evaluation

- **Is RL necessary?** Not by default. The update already says that, and I agree it must stay a reported outcome. For the course it is a requirement, and the honest framing is a learned policy compared against the strongest supervised baseline.
- **Is tile selection the right RL problem?** Yes, it is more defensible than adaptive feature selection. Its strength is the budget and the optional stop. Its weakness is the order-independence noted above.
- **Do indices carry enough information?** For vegetation, probably. For built-up in an arid city, NDBI is ambiguous against bare soil. That makes index ranking a fair baseline to beat, not a strawman.
- **Is the efficiency premise real?** Both coarse and fine models use the same free 10 m data, so the cost is only compute. With about 922 tiles, a full scan may take seconds to minutes (not benchmarked). Uzkent's motivation was the money cost of buying high-resolution images, which doesn't apply here. Decide what "expensive" means (a heavy fine model, or a much larger area to scale to).
- **Leakage prevention:**
  - split by spatial blocks at least 5 km wide;
  - add a buffer larger than the 160 m margin, preferably 1–2 km;
  - produce RL training predictions out-of-fold;
  - keep three disjoint sets: U-Net training, RL training, and the final test;
  - never split by date.
- **Does RL improve efficiency?**
  - Report IoU against fraction of tiles analysed, and the area under that curve.
  - Report the budget needed to reach 95% of full-scan IoU.
  - Measure end-to-end wall-clock time including the coarse pass and policy.
  - Use at least 5 seeds with confidence intervals.
- **Baselines.** The documented list is full scan, random, index ranking, classifier ranking, one-step policy, and coarse only. Suggested additions:
  - the oracle top-k by true `g_i`, as an upper bound;
  - coarse-confidence/entropy ranking;
  - a supervised gain regressor, which is the key competitor;
  - a simple adaptive heuristic (re-rank after each inspection using observed coarse-vs-fine disagreement). If that heuristic doesn't beat a static ranker, RL has little to gain.
- **Uzkent et al.** **[Doc]** The agent chooses resolution per image and is trained with REINFORCE in a dual-reward setting, on xView. **[Inferred]** It outputs a one-shot action vector. The update's "one-step policy" baseline is therefore the closest analogue.

## K. Open questions

1. Which PDF is the official submission, and has the mentor approved the move from detection to segmentation?
2. What does "expensive" mean in this project, and what is the deployment scale?
3. Is the Cairo polygon for training, testing, or both? Where do the extra training scenes come from?
4. Which classes are targets, given that water may be nearly absent?
5. What is the episode unit? Fixed 8×8 windows (65 actions) suit off-the-shelf algorithms, while whole scenes need a custom per-tile network.
6. Do we keep both a hard budget and a per-tile cost λ?
7. Is the FastAPI/Streamlit/Docker deliverable still in scope?
8. Does the mentor have access to very high resolution imagery from Egyptian sources?

## L. Implementation roadmap [Rec]

1. **Decisions** from section K.
2. **Data pipeline and label audit** for the polygon. Gate: class counts and visual check pass.
3. **Pre-RL analysis:** train the coarse/fine models, compute `g_i`, then oracle, index, uncertainty and supervised-ranker curves. Gate: if a supervised ranker already matches the oracle, the RL claim must be reframed.
4. **Environment and tests:** Gymnasium environment with unit tests for reward, masking and budget. This is where the 3×3 value iteration and tabular Q-learning go.
5. **Deep RL:** Double DQN with masking, then PPO if time allows.
6. **Evaluation and robustness:** unseen areas, empty scenes, failure analysis.
7. **Service and demo.**

The mapping onto the week-7 and week-10 mentor checkpoints depends on which course week the team is in, which is not recorded here.

## Course submission requirements (added after the two rule PDFs appeared)

**[Doc]** from `project-submission (1).pdf` and `Untitled document (1).pdf`:

- The project is submitted as a Docker image. It must contain the code, trained weights and a README, run on CPU only, load saved models, evaluate on test data and print the numbers, with no training at demo time.
- The evaluation run must take under 5 minutes, with pinned library versions and a fixed random seed.
- The grading machine gives 4 CPU cores, 8 GB RAM and a 2 GB `/tmp`. The image should stay under about 5 GB, run as a non-root user on Linux `amd64`, and take no command-line arguments.
- `batch` containers have no network. Input is read from `/data` (read-only, may be empty) and all output goes to `/out`. A `web` kind (Streamlit/FastAPI) must bind to `0.0.0.0` and answer within 120 s.
- The Moodle PDF needs the repository link, the exact pull/run commands, the final report, the slides and the mentor comment. The mentor must confirm that the output makes sense in their field.
- Each talk covers the problem, MDP, environment, non-RL baseline, trained agent with training curves, and an honest account of where it fails. Then the container is run live.

**Conflicts to resolve:**

- The two PDFs name different registries and tags: Docker Hub `dsai402-2627-<team-name>:final` versus `ghcr.io/<user>/proj-gXX:submission`.
- The first PDF says the image is due on Dec 14 and the Moodle PDF by "Saturday, December 20". The date of this report is 2026-12-17, and 20 Dec 2026 is a Sunday. Confirm the real deadlines on Moodle.

**[Inferred] implications:**

- Satellite data cannot be downloaded at run time. `scripts/download_data.py` is an offline preparation step, and only small derived files (the test split, cached predictions, weights) should be baked into the image.
- The cached-prediction design in the update fits the 5-minute CPU limit, because evaluation only needs table lookups.
- The `/data` mount is supplied by the graders in a format we have not been told. Ask what it will contain, and make the container fall back to baked-in sample data when it is empty.

## Implementation and measured results (2026-12-17) [Measured]

Everything below was run; the numbers are in `docs/results/` and the training logs in `docs/logs/`.

**What was built.** Offline data download and validation; spatial block split (8x8-tile blocks, 2-tile buffer);
coarse (40 m, base 16) and fine (10 m, base 8) U-Nets for the built-up class trained from scratch on the train blocks;
per-tile scene tables (14 cheap features, fine-model reveal, label-derived gains); a Gymnasium environment with
masking and a budget; baselines (random, NDBI, low NDVI, coarse-model uncertainty, ridge gain regression,
one-step REINFORCE, oracle); a Double DQN with a permutation-equivariant Q-network; an evaluation entrypoint
(`src/run.py`) and a Dockerfile.

**Segmentation models (pixel level, 10 m, threshold 0.5, val blocks).** Coarse F1 0.867 / IoU 0.765; fine F1 0.882 /
IoU 0.788. Train scores are within 0.01 of val, so neither overfits. On the test blocks the gap is larger
(merged-map F1 0.781 coarse only against 0.819 fine everywhere).

**RL result (test blocks, 5 windows, 186 tiles, evaluated once, 5 seeds).** See the table in the README. The
DQN recovers 13 / 30 / 51 % of the coarse-to-fine gap at 10 / 25 / 50 % of tiles and is not better than the
best non-RL baseline (uncertainty ranking, ridge regression or random-plus-uncertainty), which is the risk
section J named. The oracle recovers about 37 % of the gap at 10 % of tiles, so even perfect selection leaves much
of the gain spread thinly over many tiles.

**Why, from a post-hoc diagnostic on the test tables (not used to change anything).** The gain is concentrated
(best 25 % of tiles hold 72 % of the positive gain; 25 % of tiles get worse with the fine model) but only the
coarse model's own uncertainty predicts it (within-window Spearman +0.27). The spectral indices (about 0) and a ridge
regression on all 14 features (+0.01) do not. NDBI separates built-up from bare soil backwards in this scene
(AUC 0.28). The agent trained on 190 distinct tiles, which is too few to learn a better predictor than that.

**What this means for the claim.** On this data, RL tile selection is not justified over a one-line uncertainty
heuristic. Section J's other doubt also holds: the fine U-Net costs about 21 ms per tile on a CPU, so scanning every test
tile takes about 4 s and the efficiency motive is weak at this scale. These are reported as findings.

**Deviations from the plan.** Only the built-up class was modelled (water is 1 % of the area). The fine model is
from scratch (no pretrained encoder; that needs a weights download that was not approved) and smaller than planned
(base 8, 900 steps) to fit CPU training. The agent trains on the val blocks instead of out-of-fold train predictions.
The agent's DQN was trained for 1,500 episodes per seed after a first schedule proved too slow. Lambda and beta were
set once from the validation gain distribution and not tuned. The one-step baseline is a REINFORCE selector with
the same budget, not a reimplementation of Uzkent et al.

## Not verified

- The polygon was not overlaid on an OpenStreetMap basemap. The downloaded composite and WorldCover maps do show Cairo/Giza features, but place names remain inferred.
- The Sentinel-2 tile IDs and WorldCover tile names were confirmed by the catalogue search (36RTU/36RUU, N27E030/N30E030).
- No WorldCover accuracy figure or pretrained-weights availability was checked online.
- The Docker image was not built on the development PC: its Docker engine could not start until WSL2 was enabled late in the project, and the connection was then too slow and unstable for the image downloads (two local builds failed on pip timeouts and a corrupted PyTorch download). Instead the image was built and tested on a GitHub Actions Ubuntu runner (workflow `build-image`, run on the pull request): `linux/amd64`, 1.7 GB, container run with the graders' flags (read-only root, no network, all capabilities dropped, 4 CPUs, 8 GB, non-root user, empty `/data`) exited 0 in 11 s and wrote every output to `/out`. Its `results.csv` is identical to the Windows run (largest difference 0 over 62 rows). **Not yet done:** pushing the image to a registry (needs the team's group id, registry choice and credentials) and re-pulling it by digest.
- Results are from one study area, one test region and a satellite-derived label set.
