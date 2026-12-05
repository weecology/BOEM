# Species geographic priors — status and experiment plan

Branch `species-geo-priors`, worktree `.claude/worktrees/species-geo-priors` (cut from
`main` 337cf31, 2026-11-23). Goal: stop the classifier naming species that do not occur at
a flight's location and season, first using our own flight metadata, then using open
occurrence data (eBird, GBIF, OBIS, MDAT).

## Decisions (2026-11-23)

1. **GBIF is the pretraining source** for the location encoder (E4), reached after a few
   experiments. BOEM may supply its own survey data, which would come first or alongside
   it. eBird is not needed for now.
2. **Captures CSVs for the unconverted aflights are coming over Globus** (user triggered
   the transfer). No converter will be written. E0 waits for the transfer.
3. **DeepForest PR #1334 is on hold.** Metadata embeddings don't belong in DeepForest yet,
   and the PR will probably be closed eventually. How to hold that code inside BOEM is an
   open question, deferred for now. BOEM still pins DeepForest to the PR branch until then.

## Status (2026-12-04): read this first

- **Nothing running.** E6 and E7 are done (2026-12-05). **Next step, Ben's call:** a "possible or not" prior (capped penalty or
  per-species normalisation), since E7 showed the abundance-like prior is what renames rare species; or a second seed/flight order for E6.
- **Report page:** https://claude.ai/artifact/3zkhDn7pPM6dBjMcbgSR5x (source in `/blue/ewhite/b.weinstein/BOEM/geo_priors/report/`).
  It covers E0-E5 in brief and E7 in full. Add `transfer_curve.png` to its "Running now" section when E6 finishes.
- **User decisions:** no prior goes into the production pipeline yet ("still brainstorming", 2026-11-26). Test
  generalization by holding out the Gulf (2026-12-04). Get more offshore data and weight it up. Ben wants a report that
  organizes E1-E7.
- DeepForest PR #1334 is closed (2026-11-25). Its code is the local, unpushed branch `main-plus-metadata` at
  `/blue/ewhite/b.weinstein/src/DeepForest-patches/main-plus-metadata`, which this worktree's `.venv` installs.
- E3 (metadata trained into the classifier) and the in-classifier half of E4 have never been run.

## 1. Where things stand (2026-11-23)

**DeepForest PR [#1334](https://github.com/weecology/DeepForest/pull/1334)**
("Add spatial-temporal metadata embeddings to CropModel", branch `claude/friendly-beaver`)
- Open. CHANGES_REQUESTED by jveitchmichaelis on 2026-07-14. No commits since 2026-07-07.
- Merge conflicts: 12 commits ahead, **53 behind** DeepForest main. Needs a squash.
- BOEM's `pyproject.toml` pins DeepForest to this branch, so BOEM runs a DeepForest that is
  53 commits stale. Unpin once it merges.
- Reviewer asks:
  - Docs: state the lat/lon convention (decimal degrees), which fields are required, and
    how to load each checkpoint flavour. Remove the LLM-written prose.
  - Dataset: parse dates with `date.fromisoformat`, fall back per field (lat/lon present
    but no date), and store per-file metadata as a `NamedTuple`.
  - Tests: metadata columns parse correctly, and the embeddings fall in range.
  - Architecture (optional, "later"): subclass `CropModel` instead of adding conditionals.
    `src/size_metadata_model.py` (in the size worktree) already uses this pattern.

**Metadata has never been trained into any BOEM checkpoint.** Every run up to July logged
`0 rows -> Disabling metadata` because the join used the per-frame timestamp, not the
flight-start key. The join was fixed in 4f02f51, which is on main. Production then went
metadata-free (`use_metadata: false`, current checkpoint `0139af8c…`). **So a fair
with-vs-without-metadata comparison has never been run.** Every earlier "metadata does
nothing" result was measured on an encoder that never saw training data.

**Uncommitted work in progress:** `.claude/worktrees/size-metadata-classification` has
uncommitted changes from 2026-08-18 that feed object size (m) into the metadata branch
(`src/size_metadata_model.py`, `submit_meta_size.sh`). It was never run or committed.
Leave it alone. It is a natural later arm (size plus location).

**What we learned about the common eider (job notes in JOB_LEDGER, commit a06af0e):** the July 2026 Gulf
survey reported 50% *Somateria mollissima*. The boxes were sea foam at det 0.40–0.50, not
misclassified gannets. The cause is that a softmax over 70 classes with no background
class has to name something. Raising the detection floor to 0.70 fixed most of it
(cold-water share fell from 88% to 22%). **A geographic prior does not fix foam.** It only
changes which species the foam gets called. The prior's real job is choosing between
species for real birds, so evaluate it on human-verified real objects, separately from
false positives.

## 2. Data facts that shape the design

Flights with `*_captures.csv` in `metadata_aflight_csvs/`: 255 after the 2026-11-23 Globus
transfer (25 new flights, 75 new files, no existing file modified). Grouped by median position:

| Region | Flights | Months covered |
|---|---|---|
| Atlantic (FL east coast to ME) | 200 | every month except Oct |
| Gulf | 35 | Jan, Feb, Dec (LA/TX); **Jul 2026 (20 flights, FL Panhandle to the Keys)** |
| Great Lakes (Green Bay, 2021) | 12 | Nov–Dec |
| Nevada/Idaho | 8 | Mar, Dec |

- **The July 2026 Gulf survey now has coordinates** (Globus, 2026-11-23). Join check:
  more than 99.9% of the frames in its image folders match a captures `Basename`. Those
  July flights run along the eastern Gulf (Florida), not LA/TX, so "Gulf" covers two
  sub-regions.
- Two aircraft fly on the same day (SEABIRD1 in the Gulf, SEABIRD2 in Maine on
  2025-01-25). Group by `flights.csv` Asset plus Folder, never by date alone.
- 26 aflights still have no CSV: 2017–2018, 2022, 2023-04/06, `20241219_120500/131500/150200`,
  `20250217_115700`, `20260202_141900`, and `20260203_094600/142000`. Coordinates for these
  would have to come from the `.aflight` XML. Low priority unless they hold labelled crops.
- **Region and season are still partly confounded.** Gulf flights cover only Dec–Feb and
  July, while Atlantic flights cover the whole year. A learned lat/lon/day encoder
  trained on 35 Gulf flights can memorize flight identity instead of learning range. Any
  learned-metadata experiment must split by flight.
- Label Studio labels with a resolvable region: 8.5k Gulf and 6.1k Atlantic. 17k (54%) use
  old flight naming and do not resolve yet. *Somateria* has 82 Atlantic labels and 1 Gulf.
  The classifier's training crops (mostly USGS) are a larger pool; region coverage there is
  task E0.
- About 15 of the 70 classes are above species level (Laridae, Sterninae, *Larus*,
  Anatidae, Delphinidae, Aves, …) and about 10 are not birds (dolphins, seals, sharks,
  *Mola*). eBird covers neither, so we need a taxon-to-source map.

## 3. Two ways to add location

1. **Post-hoc prior (no retraining).**
   `logit_c + λ · log(max(prior_c(cell, week), ε))`.
   - The prior comes from outside data. λ and ε are tuned on validation data.
   - It is transparent, and you can switch it per survey.
   - Higher taxa take the max of their member species' priors.
   - The floor ε keeps vagrants possible.
   - This is the expected first win.
2. **Learned location embedding (PR #1334).** The encoder is trained end to end on our
   labels only.
   - Its ceiling is our own label coverage, which is thin for the Gulf.
   - **Variant: pretrained encoder.** Train a small presence-only location encoder (SINR
     style, Cole et al. 2023) on GBIF/eBird points for our 70 classes over the Atlantic and
     Gulf. Freeze it and feed its embedding into the CropModel metadata slot. The PR's
     metadata tensor is opaque to `CropModel`, so this needs no DeepForest change beyond
     a subclass (same pattern as `size_metadata_model.py`).
   - This is how millions of outside records reach the model without us labelling more.

## 4. Open data sources (rules checked 2026-11-23)

| Source | What it gives | Access | Fit |
|---|---|---|---|
| **eBird Status & Trends** | Modeled weekly relative abundance, 3 km grid, with 9/27 km versions | Request form at ebird.org/st/request. Key issued at once for non-commercial use. `ebirdst` R package. Citation and disclaimer required. | **Best first prior for birds.** Already a smoothed, effort-corrected range/season surface. Offshore values are extrapolated from shore-biased data, so pool coarsely. |
| eBird API 2.0 | Recent observations (last 30 days) | Free API key | Not useful for priors |
| eBird Basic Dataset | Raw checklists with effort, so true absences | Data request, terms prohibit redistribution | Only if we build our own model. Too heavy for a first pass. |
| **GBIF** | Presence-only occurrences, includes the eBird observation dataset | Search API needs no key but caps at 100k records per query. Bulk downloads need a free account and get a DOI. | Training points for the pretrained encoder, plus non-bird taxa |
| **OBIS** | Marine mammals, sharks, *Mola*, and at-sea seabird surveys (e.g. AMAPPS) | Open API | Non-bird classes |
| **MDAT (NOAA NCCOS)** | At-sea bird abundance models, 47 species, 10 km, US Atlantic only, v3 2024 | Free download (Duke SEAMAP) | BOEM-funded and built from at-sea survey data, so the best offshore Atlantic prior. Gulf products not confirmed; check GoMMAPPS. |

## 5. Grid resolution

These are mobile animals, and our flights sit offshore where occurrence data is thin.
Start coarse and let the data argue for finer. Treat resolution as a swept variable, not a
fixed design choice:

- **Space:** region (Atlantic/Gulf/Great Lakes) → 2° → 1° → 0.5°. H3 res 2/3 is an
  equal-area alternative to degrees. Make the coarse cell the main one, and smooth finer
  cells with neighbours.
- **Time:** annual → season (4) → month. Use circular week bins so December sits next to
  January.
- **Guardrails:** keep the ε floor, cap the prior's log-ratio, and pick the setting on
  flight-held-out data. Expectation: the region × season effect carries almost all the
  signal, because the eider case is a range-level error, not a 10 km one.

## 6. Experiments

| ID | What | Compute | Output |
|---|---|---|---|
| **E0** | Infrastructure: once the Globus captures CSVs land, build one global `Basename → (lat, lon, date, flight, region)` index; report metadata coverage per train/val split and per class × region | CPU | Coverage table; July survey gets coordinates |
| **E1** | Baseline "out-of-range" audit: current classifier on Gulf vs Atlantic flights at det ≥ 0.70. Count predicted species × region against a range table (eBird S&T presence plus an expert list). Split human-verified boxes from unverified ones. | 1 GPU, short | Out-of-range rate per region; which species absorb errors |
| **E2** | Post-hoc prior sweep: source {expert list, GBIF density, BOEM survey data if supplied, MDAT} × resolution × λ. Score on flight-held-out labelled crops with coordinates: top-1, per-region accuracy, out-of-range rate. Report validation and zero-shot holdout as separate numbers. | CPU over cached logits | Whether a prior helps, by how much, and at what grain |
| **E3** | Fair learned-metadata comparison now that the join works: PR #1334 encoder vs none, 3 seeds, **flights split by group** | 6 GPU runs | First real measurement of learned lat/lon/day |
| **E4** | Pretrained, frozen GBIF location encoder (plus BOEM data if supplied) in the metadata slot vs E3 and vs E2 | Encoder pretrain + 3 runs | Whether outside data beats our own labels |
| E5 (later) | Location + size (resume the size worktree) | — | — |

**Run order:** E0 → E1 → E2 are cheap and decide whether E3 and E4 are worth GPU time. E2
needs only GBIF data and cached logits.

**DeepForest PR:** on hold (Decision 3). E3 and E4 need the metadata CropModel code
somewhere BOEM can import it. Decide that before E3. E0–E2 do not depend on it.

## 7. Coordination

- Never switch the shared BOEM checkout (currently `dense-flock-diagnostics`). All work
  happens in this worktree.
- Other active work: dense-flock (shared checkout), detector-architecture-comparison (own
  worktree, DeepForest PR #1473), and a session uploading Label Studio review tasks.
  None of them touches `src/spatiotemporal_metadata.py` or the classifier metadata path.
- Log every sbatch in `JOB_LEDGER.md`.

## Results

### E0 (2026-11-23, no SLURM job: `scripts/geo_priors_e0.py`, ~1 min on a compute node)

Outputs are in `/blue/ewhite/b.weinstein/BOEM/geo_priors/`: `frame_index.csv` (6.81M frames),
`e0_crops_a3dc30a0.csv`, and `e0_class_by_region_a3dc30a0.csv`.

- **Frame index:** 6,814,779 frames, all from captures CSVs. Every `metadata_aws` frame was
  already covered, so it adds nothing. By sub-region: AtlanticNorth 3.89M, MidAtlantic
  0.98M, SouthAtlantic 0.46M, GulfEast 0.53M, GulfWest 0.52M, GreatLakes 0.26M,
  InlandWest 0.17M.
- **Reference classifier is 0139af8c** (trained 2026-11-20, on the pool that includes the
  July 2026 Gulf labels). main's `finetune.yaml` still points at the August checkpoint
  a3dc30a0, which predates the July labels. Both are tabulated; numbers below are 0139af8c.
- **Coverage of 0139af8c crops (51,585 train+val):** captures (exact coordinates) 32,011
  (62%); NYSERDA (NY Bight, region only) 12,476; `boemy1/2` 6,828 and unknown 270 have no
  location. **`boemy` is ignored by user decision.**
- **Gulf is 1,005 crops (1.9%):** Feb 346, Jul 454, Dec 205. Only 4 of 73 classes have
  more than 50 Gulf crops. Royal tern has the most: 334 Gulf vs 711 Atlantic.
- **Why so few, despite 33.8k human-labelled Gulf boxes in the classifier's classes
  (1,146 frames)?** All Label Studio annotations *do* reach `training/crops` and the
  classifier pool. The Gulf boxes are lost downstream:
  1. They are frame-poor flocks. For example, 490 frigatebird boxes sit in 14 frames, and
     5,184 royal tern boxes in 148 frames.
  2. The split is by parent frame, and the class-balance cap is 4× the median count.
  3. The two-word filter drops coarse labels (`Bird`, `Laridae`, `Sterninae`, `Aves`).
  (An earlier draft said the Gulf Label Studio labels never reached training. That was
  wrong; see the 2026-11-23 conversation.)
- **Evaluation set:** 16,336 human-labelled Gulf boxes in the classifier's classes, in
  590 frames that are not in 0139af8c's train split (GulfWest 12,274, GulfEast 4,062).
  The frames are held out, but the flights are not. Top classes: Morus 6,395, Larus
  argentatus 4,157, Thalasseus maximus 1,626, Chelonioidea 1,190, Phalacrocorax 1,139.
- **Implication for E3:** a lat/lon encoder trained only on our crops sees 1,005 Gulf
  examples. It can learn little range information from that, which strengthens the case
  for E2 and E4. A cheap side experiment: **cap per region × class rather than per class**,
  so dense Gulf flocks are not downsampled away.

### E0 correction and E1/E2 (2026-11-25; jobs 52788893 + CPU scripts)

**E0's 16,336-box Gulf evaluation set is mostly invalid.** In `training/crops/<frame>.csv`,
15,338 of those Gulf rows (94%) have `(0,0,0,0)` boxes with a species label (25 flights, e.g.
`C1_L10_F13152_T20260201_172851_628.csv`). The real coordinates are in
`annotations/train/<flight>/<date>.csv`, on the full `.jpg` frame. Cropping a zero box gives a
corner of the tile, so 0139af8c scores 4% on them. About 8% of the Atlantic held-out boxes are
also zero (SouthAtlantic 304 of 315). **Training is unaffected.** The zero boxes are detection-eval markers. `USGS_classification.py`
(line 309), `USGS_hierarchical.py` and `src/classification.py` already drop any row with a
zero coordinate before the split, so 0139af8c's train and val crops, and the 1,005 Gulf crops,
come from real boxes. E0's crop-coverage table stands. Only E0's 16,336-box "evaluation set"
was wrong. The eval scripts now drop zero-area boxes at load.

Valid boxes only, 28,170 held-out (`scripts/geo_priors_e1_e2.py`, report in `geo_priors/e1_e2_report_0139af8c.txt`;
baseline 0139af8c, logits from `scripts/geo_priors_eval_logits.py`, GBIF counts from
`scripts/geo_priors_gbif.py`). Held-out frames, human labels, no unverified boxes, so the
human-verified vs unverified split in E1 is not possible here.

- **E1:** accuracy GulfWest 62% (824 boxes), GulfEast 60% (174), AtlanticNorth 80%, MidAtlantic 89%.
  Out-of-range predictions (fewer than 20 GBIF records of the predicted class in the sub-region)
  are 7.5% of GulfEast and 2.8% of GulfWest boxes, and zero in the Atlantic. Absorbers: *Melanitta
  fusca* and *Somateria mollissima* (Gulf), grey seal, puffin. Only 36 boxes (0.13%) are errors a
  prior could fix.
- **E2:** a coarse GBIF prior does not help. Tuned on one flight half and scored on the other,
  macro accuracy moves +0.012 and -0.005. In the Gulf it hurts (box 0.619 to 0.485 at the best
  setting). Atlantic gains 0.4 points box, 2 points macro. Caveat: only 998 valid Gulf boxes.
- **Reading:** on real birds the classifier rarely names an out-of-range species. The eider
  failure was foam (detection), which a prior cannot fix. A GBIF prior at region grain has no
  headroom here; do not spend E3/E4 GPU time until the zero-box question is resolved.

### E4a: SINR location encoder, BOEM vs GBIF vs both (2026-11-30, CPU, no SLURM job)

Scripts: `scripts/geo_priors_gbif_points.py` (391,231 GBIF points, 73 classes, lat 24-47 / lon -100 to -60,
2000-2026, up to 600 per class x month), `scripts/geo_priors_sinr.py <arm>` (SINR-style encoder: Fourier
features of lat/lon/day -> 4 residual blocks (256) -> linear head, whose rows are the species embeddings;
"assume negative, full" loss), `scripts/geo_priors_sinr_viz.py`. Outputs in `geo_priors/sinr/<arm>/`, figures in
`geo_priors/sinr/figures/`. Scored as a prior (logit + lam * log presence) on 26,645 valid held-out boxes;
encoders with BOEM data are trained WITHOUT the scored half's flights, and lam is tuned on the other half.

| Arm | box acc f0 / f1 | macro f0 / f1 | Atlantic box | Gulf box (n=896) |
|---|---|---|---|---|
| baseline 0139af8c | 84.8 / 77.0 | 58.8 / 57.7 | 82.8 | 63.4 |
| boem (9,193 rows) | 84.9 / 77.5 | 58.8 / 57.7 | 83.1 | 63.8 |
| gbif | 84.5 / 79.0 | 60.2 / 62.1 | 83.5 | **57.3** |
| **boem_gbif** | **85.9 / 80.9** | **60.5 / 61.3** | **84.7** | **69.2** |

- BOEM labels alone carry no transferable range signal. GBIF alone helps the Atlantic but breaks GulfWest
  (38 correct herring gulls -> kittiwake). Combined, the prior gains everywhere: +1 to +4 box, about +2 to +4 macro.
- This is E4's encoder used post hoc. It is not yet fed into the CropModel metadata slot.
- Caveats: lam picked at the grid edge (2.0) for one gbif fold; GBIF is coastal/eBird-biased, with few
  offshore points; one BOEM training crop labelled *Somateria* sits off FL in July (likely a mislabel).

### E4b: spatial scale (2026-11-30, job 53580170 + CPU range-mask sweep)

Blur = Gaussian jitter on every BOEM+GBIF training point (`geo_priors_sinr.py boem_gbif <sigma>`). Held-out means of halves:

| Prior | box | macro | Gulf box |
|---|---|---|---|
| none | 80.9 | 58.2 | 63.4 |
| encoder, sigma 0 | 83.4 | 61.1 | 69.0 |
| encoder, sigma 1 deg | **84.2** | 60.3 | 66.1 |
| encoder, sigma 2.5 deg | 83.5 | 59.0 | 66.0 |
| encoder, sigma 5 deg | 83.3 | 58.4 | 65.4 |
| binary range mask, 0.5 deg cells (`geo_priors_range_mask.py`) | 81.8 | 59.3 | - |
| binary range mask, 5 deg cells (full-sample best) | 81.0 | 58.3 | - |

- A probability floor (eps 1e-3 to 0.2) never helped. Blur spreads probability thinner instead of widening ranges.
- The 5 deg yes/no mask is safe (rules out the true species in 0.02% of boxes) but gains nothing: on real birds the
  classifier rarely makes range-scale errors (consistent with E1). The gain is within-range, nearshore vs offshore by season.
- Every resolution keeps grey seal at ~0 in the Gulf. The test set is inside the surveyed range, so it cannot reward
  tolerance of new locations. Next: a held-out-region test (drop GulfEast BOEM data from the encoder, score GulfEast).
- Probable BOEM mislabels: *Somateria* off FL in July; *Halichoerus grypus* on the TX coast (Jan) and in the FL Keys (Jul).

### Production audit (2026-11-26, `scripts/geo_priors_production_audit.py`, output `geo_priors/production_audit_report.txt`)

1,538 production predictions from the sampled pools of 31 flights; those with coordinates are all Gulf. Predicted species has fewer than
20 GBIF records in the sub-region for 8.3% of GulfEast and 9.9% of GulfWest predictions (10% at classifier score <= 0.5,
2.7% above 0.9). Largest: *Somateria mollissima* 43 (mean score 0.29, foam), grey seal 14. A hard range mask on the held-out
labelled boxes fixed 5 and broke 0 of 28,170. Not implemented (user decision).

### E6: Atlantic -> Gulf transfer (2026-12-04, jobs 54240168, 54240235/54245745/54254055, 54254056, DONE)

Question: how much does a GBIF+BOEM location prior help in a survey area the classifier has little or no data from?

- **Base:** 40,111 train / 3,371 validation crops of 0139af8c known to be outside the Gulf (71 classes). Crops with no known
  location (boemy1/2, unknown) are excluded, because they could be Gulf.
- **Gulf:** all 2,515 valid labelled boxes (30 flights, 44 classes), in two folds by calendar day, so both aircraft and
  neighbouring tracks of a day stay together. Train on x% of one fold's flights (nested, seeded order), test on the other.
- **x axis:** 0, 10, 25, 50, 100% of the available half. 9 classifiers: one at 0%, then 4 fractions x 2 folds.
- **Lines:** image classifier alone; the same classifier + prior. The encoder sees only the Gulf flights its classifier saw.
  Its weight is tuned on non-Gulf validation crops with flight-held-out encoders, never on Gulf labels.
- **Limits fixed in advance:** *Fregata magnificens* and *Eudocimus albus* have no non-Gulf crops, so the 0% model cannot name
  them and no post-hoc prior can fix that. *Larus argentatus* is 41% of Gulf boxes, so read the macro panel too. One flight
  ordering and one seed.
- **Training settings (found 2026-12-04):** `src/classification.train()` sets `model.batch_size/lr/num_workers`, but CropModel reads
  `config["cropmodel"]`, so BOEM's `batch_size: 96, lr: 1e-5, workers: 8` are ignored. Checkpoint 0139af8c shows 535,500 steps in 45
  epochs (batch 4, 47,600 crops) and a final lr of 1.25e-5 (1e-4 halved three times). E6 runs the same effective settings, so it is comparable
  with production. Whether to fix `train()` is Ben's call: it would change the production recipe.
- **Metric warning (2026-12-04, from the 0% and 100% runs):** flight 20241220_104800 holds 769 dim, sitting herring gulls, 31% of all Gulf boxes. The
  1-epoch smoke model scored 0.66 on fold A by calling most of them herring gull; the 45-epoch 100% model scores 0.33 there, and the species averages
  are equal (0.257 vs 0.265). Read the panel without that flight and the species average, not "all boxes" alone.
- Both prior variants (coast-heavy GBIF; plus ship surveys) are plotted, fixed before the 10-50% runs finished.
- Smoke test 54240165 (1 epoch, fold B at 50%): passed, 4m55s, Gulf test accuracy 0.658. Not a result.
- Scripts: `geo_priors_transfer_{data,train,prior,eval}.py`, `geo_priors_gbif_offshore.py`.

### E7: frigatebird location probe (2026-12-04, job 54240170, DONE)

Six held-out frigatebird crops (5 from 0139af8c's validation split, 1 in neither split), moved over the Gulf and South Atlantic with their image
scores fixed. The first download had 11 frigatebird points in the open Gulf; GBIF has 134. The encoder is also trained with uniformly
random points as absences, so "black" in the range maps can mean "never surveyed". Compared: current encoder, 1 degree blur, plus 2,954 open-Gulf
records (40 classes, mostly NOAA SEFSC ship surveys) as an equally weighted source, and an effort gate that fades the prior out where
few surveys exist. Script: `geo_priors_probe.py`.

**Result.** Encoders trained without the four flights that photographed frigatebirds. Image alone names 4 of 6 correctly (the other two:
*Tursiops truncatus*). Share of those 4 images x open-Gulf cells (25-27.3 N, 96-84.5 W) still named frigatebird, July:

| Prior | strength 1 | 4.47 | 10 | 20 |
|---|---|---|---|---|
| GBIF + BOEM | 100% | 100% | 84% | 45% |
| same, 1 degree blur | 96% | 88% | 55% | 22% |
| + open-Gulf ship surveys | 81% | 34% | 14% | 6% |
| + ship surveys, effort gate | 86% | 48% | 21% | 12% |

- **Black on the map does not block the name.** Presence is ~0.5% in the open Gulf, but it is near zero for every species there, so the
  prior has no preference. What flips the name is another species scoring much higher at that place.
- **The flips are in surveyed water**, including where the birds were really photographed (W Florida). At strength 1, 3 of 4 correct
  birds survive at their own location (bird 1, image margin 1.9, becomes a dolphin); at 4.47, 2 of 4. Same for all four variants.
- **Adding ship surveys made it worse.** Likely reason, not tested: they hold more dolphin, laughing gull and turtle records than
  frigatebird records, so the encoder learns relative abundance, not "can it occur". The effort gate recovers a little; the gate on the
  coast-heavy encoder was not run.
- The six birds come from 3 flights (12-13 July 2026); 4 are usable. Illustration, not an accuracy estimate.
- **Next idea:** a prior that only says "possible or not": cap the penalty, or normalise each species by its own peak presence.
- Files: `geo_priors/probe/{probe_figure.png,probe_summary.csv,probe_true_locations.csv,birds.png}`; plot: `geo_priors_probe_plot.py`.

**E6 result.** `geo_priors/transfer/{transfer_summary.csv,transfer_curve.png,per_box.csv}`. Accuracy (%) on held-out Gulf days, coast-heavy
GBIF + BOEM prior, 95% intervals from a bootstrap over test flights:

| Gulf flights in training | Boxes without the gull flight: image | + prior | gain | Species average: image | + prior | gain |
|---|---|---|---|---|---|---|
| 0% | 33.5 | 38.8 | +5.3 (2.9 to 8.6) | 18.9 | 22.7 | +3.7 (2.7 to 6.1) |
| 10% | 42.1 | 46.6 | +4.5 (2.8 to 6.8) | 26.1 | 31.0 | +4.9 (3.2 to 7.8) |
| 25% | 46.3 | 51.1 | +4.8 (1.4 to 7.4) | 28.1 | 32.1 | +3.9 (-1.2 to 6.4) |
| 50% | 49.2 | 53.9 | +4.6 (2.2 to 7.0) | 32.1 | 35.7 | +3.6 (-1.0 to 5.8) |
| 100% | 47.9 | 55.9 | +8.0 (4.2 to 11.2) | 30.0 | 36.7 | +6.8 (2.8 to 8.9) |

- **The prior adds a roughly constant 4-5 points at every amount of Gulf data** (8 at 100%). It does not matter more when local data is
  scarce, which was the hope. The intervals overlap, so "constant" means no detectable trend, not proof of none.
- **Local labels beat the prior:** 10% of the available Gulf flights (about 2 flights) gain 8.6 box points; the prior alone at 0% gains 5.3.
  The two add up: 10% + prior = 46.6.
- **The curve flattens after 25-50%.** The dip from 50% to 100% for the image classifier is within single-seed noise.
- Ship-survey variant: about the same (gain at 0%: +5.0 box, +3.9 species), worse at 10-25% on all boxes.
- Who gains: at 0%, turtles (+27 points), pelican (+13), dolphin (+9), loon (+8); slight losses for goldeneye, eider, bufflehead (-3 to -6).
  At 100%, pelican, laughing gull, loon and herring gull gain 11-23. GulfWest gains more than GulfEast with Gulf data (36.9 -> 47.3 at 100%).
- All-box numbers (gull flight included): 28.6 -> 32.1 at 0%, 40.6 -> 49.7 at 100%.
- Limits: one seed, one flight order, 2 day-folds; image accuracy here (19-49%) is far below the 76% on non-Gulf validation crops.
