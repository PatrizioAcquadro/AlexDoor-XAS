# SAM3 and Point2Pose selection

See [the maintained perception pipeline](../topics/shared-door-perception.md) for the current implementation. Each study below preserves its own evaluation conditions and evidence.

- [Unified video frontend](#unified-video-frontend)
- [Selected development configuration](#selected-development-configuration)
- [Residuals after filtered renewal](#residuals-after-filtered-renewal)
- [Persistent inspection and tracking](#persistent-inspection-and-tracking)
- [Operational timing and light peaks](#operational-timing-and-light-peaks)

## Unified video frontend

Which single persistent SAM frontend best balances fixed-target quality, continuity and
full-pipeline resources?

October 7 comparison: SAM3/SAM3.1 with periodic reconditioning ON/OFF, one original object, all
2,858 original captures per condition and three frozen physical targets. P2P retains graph OFF,
partial batches ON, rollback OFF, five inliers/4 mm, all-query TAPIR and vectorized SDF. Changing
initialization and subsequent masks together makes this a pipeline comparison.

**Outcome**

**Select original SAM3 with detection reconditioning OFF as the experimental reference.** It
improves ON availability across all bounds/targets but does not win every metric or tail. Primary
ON/OFF results retain all scheduled frames:

| Condition | SAM3 period | Correct availability 10/15/20 mm | Accepted precision 10/15/20 mm | Maximum correct gap 10/15/20 mm (s) | Last 5 s correct 10/15/20 mm |
|---|---|---:|---:|---:|---:|
| light | 16 (ON) | 57.73/94.16/98.92% | 57.85/94.35/99.12% | 3.817/0.167/0.050 | 9/209/280 |
| light | 0 (OFF) | 70.33/96.19/99.86% | 70.35/96.22/99.89% | 3.100/0.100/0.017 | 2/212/298 |
| nominal | 16 (ON) | 70.40/73.58/73.65% | 95.36/99.67/99.76% | 6.350/6.350/6.350 | 0/0/0 |
| nominal | 0 (OFF) | 87.40/96.54/97.73% | 89.21/98.54/99.75% | 0.150/0.117/0.117 | 153/232/241 |

SAM3.1 unbounded attempts fail after 1,313/1,151 masks, leaving only 45.84/40.17% full scheduled
availability despite perfect prefix precision. Bounded history exactly matches these prefixes,
reduces allocator peaks to 5.06 GiB and completes both runs; that is a resource repair, not
material-tracking improvement. SAM3.1 OFF still regresses nominal quality and is retired.

Selected SAM3 OFF retains a nominal 43.10 mm accepted peak, weaker light accuracy than the older
baseline and memory growth. Fixed-frame seed/renewal contamination precedes reconditioning; mask
presence and semantic ID are distinct from native/geometric support. Subsequent
[bounded memory and renewal filtering](#selected-development-configuration) are separate interventions.

**Limits and evidence**

All nonseed requests exceed 150 ms. The seed stays in availability denominators and is excluded from
errors. Resource failures remain distinct from native losses; native return is not original-material
recovery. One door, ideal depth and differing seed histories do not qualify hardware, contact or
full A3/A4 inputs.

Evidence roots under `outputs/evidence/b1/perception/`: `p2p-sam3-unified-01/`,
`p2p-sam3-followup-01/`, `p2p-unified-consolidation-01/`. Full three-target distributions,
resources, failed prefixes and material audits remain in their comparison JSON/reports. Git:
`7404a41`, `740ee57`, `21c2abf`, `72532e1`, `f3d8797`, `563847a`; historical source `57ad483`.

## Selected development configuration

Can bounded causal SAM3 memory preserve behavior, and does applying the already configured renewal
depth gate improve the selected trajectory?

Two separately attributed interventions preserve original 31 s initialization and both 2,858-capture
histories. Memory-only `b911887` retains native useful conditioning/pointers and indices without
unbounded CPU offload. Quality `bc6fca5` applies the previously inactive native 10 mm/radius-2
depth-edge filter only to selected renewal points, leaving initialization and masks unchanged.

**Outcome**

Memory-only replays have zero differing masks, poses, decisions, reference history or registration
traces. SAM final allocation falls 7.84→3.66 GiB and peak 8.39→4.21 GiB; CPU high-water falls to
7.46 GiB. No nonseed request meets 150 ms. **Retain bounded memory for the selected recipe.**

The independent quality comparison retains original targets and all 2,858 scheduled captures:

| Condition | Original target | SAM3 OFF availability % 10/15/20 mm | New gate availability % 10/15/20 mm | New gate accepted precision % 10/15/20 mm |
|---|---:|---:|---:|---:|
| light | 0 | 70.33/96.19/99.86 | 85.83/99.79/99.93 | 85.86/99.82/99.96 |
| light | 1 | 69.03/94.05/99.76 | 87.12/99.90/99.93 | 87.15/99.93/99.96 |
| light | 2 | 71.66/97.13/99.90 | 83.80/99.58/99.93 | 83.83/99.61/99.96 |
| nominal | 0 | 87.40/96.54/97.73 | 99.13/99.72/99.86 | 99.19/99.79/99.93 |
| nominal | 1 | 86.21/96.50/97.76 | 99.13/99.69/99.86 | 99.19/99.75/99.93 |
| nominal | 2 | 87.82/96.68/97.76 | 98.74/99.65/99.83 | 98.81/99.72/99.89 |

The renewal gate improves all three target availabilities, but light position maximum grows
21.26→23.82 mm and rotation p95 grows 0.69→1.10 degrees; nominal rotation p95 grows 0.47→0.68
degrees despite better position and no native losses. Light 10 mm final-five-second target-0 correct
support remains only 8/301. **Retain the gate as the selected experimental recipe with these
tradeoffs.**

**Limits and evidence**

Light per-call rejection totals/identities are unavailable because an observer joined acquisition ID
to native index. All 354 admitted light references pass the configured gate; nominal retains full
rejection events. Missing counts are not zero and no inference replay repaired instrumentation.
Bounded history does not bound total P2P map/TSDF state or qualify material identity,
hardware/contact or freshness.

Evidence: `outputs/evidence/b1/perception/p2p-sam3-selected-01/`; complete memory equivalence,
`quality-comparison.json`, `quality-birth-gate-audit.json`, `report.md` and original
target/gap/resource records. Current settings are canonical in `configs/point2pose_selected.json`;
further diagnosis: [Residuals after filtered renewal](#residuals-after-filtered-renewal).

## Residuals after filtered renewal

What causes the remaining selected-trajectory position/orientation errors, and does the evidence
justify one new observable correction?

Saved-data diagnosis `9aefffa` retains all 2,858 rows per condition and stable reference IDs.
Integer-truncated pixel lifting and the native rigid inverse reconstruct birth/current points;
reference birth bias, promotion changes and current correspondence are compared as vectors.
Evaluator rigid motion/hull membership remains an explanatory proxy, not runtime material truth.

**Outcome**

Light final-five-second moving-born inliers show:

| Moving-born tail inliers | Median / p95 / maximum norm (mm) |
|---|---:|
| Bias already in reference at birth | 10.98 / 19.34 / 21.43 |
| Reference change during promotion | 3.46 / 11.68 / 13.03 |
| Total current reference bias | 13.63 / 24.03 / 25.79 |
| Current correspondence displacement | 3.59 / 8.95 / 19.34 |

Frozen local fits reduce persistent bias when evaluator-corrected birth coordinates replace stored
references, but still leave a 20.22 mm peak; removing promotion changes alone leaves 24.16 mm. These
counterfactuals do not establish a deployable correction. Nominal’s 39.7 s position cluster
predominantly follows fixed frame support; excluding it by oracle membership leaves only one pair.

Full orientation deterioration is real on matched accepted rows. SDF usually improves orientation,
while the 38.8833 s nominal angular maximum validly falls back from a more accurate but three-inlier
SDF pose to the supported cluster. Neither globally disabling SDF nor weakening five-inlier support
is justified.

**Retain bounded SAM3 OFF plus the renewal depth gate.** No additional inference control or
correction replay follows; reference, correspondence, rotation and target-lever effects remain
coupled.

**Limits and evidence**

Light rejected-reference identities/counts remain missing; admitted points cannot prove how much
useful spread was removed. Approximate hull labels and birth-transport markers are not independent
material annotations. Scalar residual medians do not add as a causal budget. The evaluator’s
original convention mismatch remains recorded without inference retry.

Evidence: `outputs/evidence/b1/perception/p2p-sam3-residual-02/`, `summary.json`,
`source-audit.json`, same-ID image pairs and complete stage timelines. Preserve
`p2p-sam3-followup-01/hull_evaluator.py`, prepared collision geometry and
`p2p-performance-01/full-target-evaluation.json`.

## Persistent inspection and tracking

Does one persistent SAM3 session support inspection-to-tracking integration without weakening
initialization or transferring historical quality claims?

Implementation `472f6af`, explicit math `95b831a` and publication timing `a12fd4b` share the
selected recipe across scan/live/replay/offline. Separate SAM2/GroundingDINO workers are retired;
SAM3 and P2P remain isolated. Historical 33-row CUDA prefixes first match masks, poses, decisions
and traces exactly. Independent attempts then process all 4,718 captures from reset, initializing
P2P at 25.016667 s with 3,217 native outputs.

**Outcome**

Inspection history and seed differ from the historical 31 s replay. Full scored opening results
retain all 2,858 captures and the same three physical targets; slashes denote 10/15/20 mm with 5
degrees:

| Condition | Target | New availability % | New precision % | Saved availability % | Saved precision % | New position p95/max mm | Saved p95/max mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| light | 0 | 87.58/97.55/98.81 | 87.82/97.82/99.09 | 85.83/99.79/99.93 | 85.86/99.82/99.96 | 11.814/45.213 | 12.163/23.822 |
| light | 1 | 86.53/97.55/98.74 | 86.77/97.82/99.02 | 87.12/99.90/99.93 | 87.15/99.93/99.96 | 12.147/44.999 | 11.985/24.444 |
| light | 2 | 87.54/97.38/98.78 | 87.79/97.65/99.05 | 83.80/99.58/99.93 | 83.83/99.61/99.96 | 11.652/46.617 | 12.385/23.727 |
| nominal | 0 | 98.25/99.79/100.00 | 98.25/99.79/100.00 | 99.13/99.72/99.86 | 99.19/99.79/99.93 | 8.524/19.557 | 7.435/31.475 |
| nominal | 1 | 98.64/99.83/100.00 | 98.64/99.83/100.00 | 99.13/99.69/99.86 | 99.19/99.75/99.93 | 8.246/18.468 | 7.083/30.199 |
| nominal | 2 | 97.62/99.76/99.97 | 97.62/99.76/99.97 | 98.74/99.65/99.83 | 98.81/99.72/99.89 | 8.834/20.933 | 7.985/32.814 |

There are zero native losses; light retains eight nonseed geometric-spread refusals and nominal
none. Light target-0 position maximum grows to 45.213 mm while nominal falls to 19.557 mm. Different
initialization/history prevents calling this numerical equivalence or a uniform quality improvement.

Serial request p95 is about 260/246 ms with zero timely requests. **Maintain the shared lifecycle,
while leaving qualification open.** The first ambiguous light attempt and its unprocessed suffix
remain; its legacy interrupt label is clarified as an agent diagnostic stop, not a human request.

**Limits and evidence**

The new seed precedes the scored opening; historical seed-denominator differences are not
improvement. Independent ownership/material recovery, absolute initialization, hardware/FK/floor
uncertainty, 150 ms publication and action/load/stop qualification remain open. Lifecycle validation
does not restart the separate policy pilot.

Evidence: `outputs/evidence/b1/perception/persistent-sam3-20261008/`, historical/final prefix
checks, original and selected complete attempts, `comparison.json`, `history-audit.json`,
masks/traces and resource records. Operational follow-up:
[Operational timing and light peaks](#operational-timing-and-light-peaks).

## Operational timing and light peaks

What quality and age does the selected provider deliver with continuous ingress, and what explains
dense light peaks?

Selection `402b832` and measurement `6c3f872` retain observed-only same-capture references and
immutable capture times. Offer all 4,718 recording arrivals at 60 Hz, then run a separate 65 s
parked-arm stationary live diagnostic with one renderer. Score processed outputs and
skipped/all-scheduled denominators separately; a later saved-mask bridge changes one controlled
historical boundary.

**Outcome**

Complete timing/resource accounting distinguishes recording from concurrent live:

| Measurement | Continuous recording | Concurrent stationary live |
|---|---:|---:|
| Inputs / publications / replaced | 4718 / 234 / 4484 | 1331 / 141 / 1190 |
| Offered acquisition rate Hz | 60.00 | 20.53 |
| Seed acquisition / publication s | 25.0167 / 26.9596 | 26.2800 / 28.9614 |
| Steady publications, defined seed capture +5 s | 185 | 109 |
| Effective steady publication rate Hz | 3.79 | 3.24 |
| Complete service p50/p95/max ms | 222/595/703 | 291/324/354 |
| Observation age at publication p50/p95/max ms | 246/610/730 | 315/346/375 |
| SAM3 p50/p95 ms | 108/199 | 136/144 |
| P2P including IPC/export p50/p95 ms | 113/393 | 154/186 |
| Publication p50/p95 ms | 2.36/3.56 | 1.15/2.08 |
| Latest-slot wait p95/max ms | 0.021/51.9 | 0.042/61.8 |
| Poll wait p50/p95 ms | 9.14/15.22 | 14.94/33.77 |
| Geometry maximum during inspection s | 2.910 | 5.608 |
| Simultaneous sampled GPU / RSS peak GiB | 7.727 / 5.631 | 12.128 / 11.937 |
| Steady publications within 150 ms | 0/185 | 0/109 |

No result qualifies 150 ms. Stationary live has 117 accepted processed outputs within 10 mm/5
degrees relative to its own seed; that is not absolute initialization or opening quality. The first
live attempt had no eligible reference; the repaired initial-view run saved operating data but
failed post-run reset reporting. It remains a failed diagnostic command, and was not repeated to
improve its label.

Dense saved-light peaks involve reference birth/promotion bias and narrow or fixed/moving support.
The controlled saved-mask bridge retains 12 refusals and a new 74.55 mm accepted peak: masks and P2P
initialization/history both matter, with no unique isolated cure. The proposed
[temporal renewal prerequisite](perception-registration.md#temporal-support-for-reference-promotion) subsequently fails before CUDA
activation.

**Limits and evidence**

Sampled post-ready GPU/RSS peaks do not certify startup spikes. Relative stationary support, native
return and finite rejected outputs do not establish original-material recovery, physical occlusion,
hardware/contact or A3/A4 qualification. Dense acquisition-time bridge quality is separate from
approximately four-Hz sparse operational tracking.

Evidence: `outputs/evidence/b1/perception/sam3-operational-20261008/` and the preserved integrated
dense light attempt; selection requests, every input/publication/replacement, quality/failure/reset
records, peak audits and controlled bridge outputs remain. Git: `402b832`, `6c3f872`, `fe41e1f`,
`9cb0a17`.
