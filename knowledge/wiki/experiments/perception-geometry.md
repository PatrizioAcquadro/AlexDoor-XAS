# Geometry, hinge estimation and action consumers

See [the maintained perception pipeline](../topics/shared-door-perception.md) for the current implementation. Each study below preserves its own evaluation conditions and evidence.

- [Two failure windows](#two-failure-windows)
- [Initialization and hinge estimation](#initialization-and-hinge-estimation)
- [Observed geometry and the SDF Jacobian](#observed-geometry-and-the-sdf-jacobian)
- [Evaluation and isolated performance](#evaluation-and-isolated-performance)

## Two failure windows

How do saved native tracking errors affect the observed zone, its normal and conditional downstream
targets, and where do failures arise?

Saved-data diagnosis `28626c1` compares original (`59abf31`) and bounded (`2b127b4`) histories: all
2,858 rows and five/six candidates per condition. No inference or policy run occurs. Evaluator truth
transports the immutable seed zone and saved targets; it never enters runtime decisions.

**Outcome**

Zone-point, oriented-normal and full-rotation errors are distinct. Conditional teacher-target
transport assumes the intended local target; it is neither actual A4 prediction error nor complete
A3 reference error.

| Primary condition/system | Accepted rows | Zone point p95 / max, mm | Normal p95 / max, degrees | Conditional teacher target p95 / max, mm |
|---|---:|---:|---:|---:|
| light baseline | 2,311 | 7.79 / 22.37 | 1.18 / 6.22 | 15.38 / 48.28 |
| light bounded | 2,791 | 15.43 / 45.17 | 1.20 / 5.17 | 16.66 / 23.18 |
| nominal baseline | 1,582 | 10.20 / 36.07 | 1.18 / 9.06 | 11.91 / 69.01 |
| nominal bounded | 2,282 | 9.28 / 178.61 | 0.40 / 29.81 | 7.28 / 116.23 |

At nominal 45.6667 s graph publication changes frontend 2.92 mm/0.58 degrees to 178.61 mm/32.73
degrees. Published map consistency can coexist with incorrect original material geometry. Light
deterioration at 52.1333 s exposes changed reference/correspondence support rather than an isolated
composition error. No better intermediate pose is substituted.

Keep baseline and bounded failures distinct. Investigate publication/support consistency and
material evidence during replacement before choosing a further intervention.

**Limits and evidence**

The interrupted unbounded histories retain 1,506/2,239 missing rows. Relative alignment, apparent
next-frame recovery and conditional targets do not supply closed reference, physical hinge,
original-material identity, loaded contact, hardware calibration or 150 ms publication.

Evidence: `outputs/evidence/b1/perception/point2pose-consumer-diagnosis-01/`, saved evaluators,
original per-candidate metrics and `nominal-three-frames.png` / `light-three-frames.png`. Git:
`28626c1`; source boundary `3430808`.

## Initialization and hinge estimation

Which A3/A4 prerequisites are actually available from observed closed initialization, and what
blocks later use?

Saved analysis `4c2aa27` uses all 2,858 original rows per light/nominal partial-only opening,
31–78.6167 s, retaining five/six candidates. Independent seed images and evaluator annotations
distinguish the task’s closed/unlatched protocol from image evidence. A separate bounded CUDA
profile measures existing computation without changing tracking.

**Outcome**

The observed closed normal gives static yaw errors 0.05093/0.04776 degrees. It suffices for the
algebraic rotation of A3 free vectors, but neither the seed point nor that rotation supplies a
physical hinge, contact point or complete operational reference.

| Primary hinge diagnostic | Light | Nominal |
|---|---:|---:|
| First numerical fit, acquisition time | 51.3667 s | 39.5500 s |
| Delay from 31 s seed | 20.3667 s | 8.5500 s |
| Estimated opening magnitude at first fit | 23.40 degrees | 6.33 degrees |
| First origin error measured by evaluator | 34.08 mm | 49.18 mm |
| First calculated position bound | 392.30 mm | 1001.72 mm |
| Fits / scheduled rows | 1636 / 2858 | 2345 / 2858 |
| Origin error p95 over available fits | 31.23 mm | 26.23 mm |
| Calculated position bound p95 / minimum | 600.17 / 171.06 mm | 921.86 / 212.25 mm |
| Relative angle error p95 over available fits | 0.438 degrees | 0.422 degrees |
| Fits with calculated origin bound at most 1 cm | 0 | 0 |

The first numerical hinge is delayed and its origin uncertainty is not qualified. Better point error
cannot replace a complete uncertainty bound. Registration/SDF is the measured computational hotspot;
a vectorized Jacobian is the separately evaluated successor in
[Observed geometry and the SDF Jacobian](#observed-geometry-and-the-sdf-jacobian).

Keep the shared [pre-A4 protocol](../topics/pre-a4-initialization-and-hinge-budget.md) independent of
action representation. Bounded articulation before a physical hinge exists would require a
separately admitted Cartesian path, contact/load feedback, continuous sweeps and stops; none is
implemented here.

**Limits and evidence**

Partial-only accepted precision remains 85.75/86.94% and point p95 11.89/12.30 mm. Ideal depth,
vertical-axis assumptions and original 63.7209-degree motion do not establish other handedness,
inclined axes, hardware calibration, original-material recovery, loaded control or 150 ms freshness.

Evidence: `outputs/evidence/b1/perception/p2p-a3a4-diagnosis-01/`, saved seed/context images,
geometry/hinge audits and CUDA profiles. Git: diagnosis from `4c2aa27`, geometry follow-up baseline
`e3dc046`.

## Observed geometry and the SDF Jacobian

Can explicit observed reference/angle support improve geometric diagnosis, and can vectorized
Jacobian assembly reduce cost independently?

From `e3dc046`, geometry recomputation uses both saved complete openings (31,438 candidate rows),
preserving tracker output. A separate CUDA comparison alternates scalar/vector refinements on 482
original frames and 2,640 paired refinements with identical SDF inputs, decisions and RNG.

**Outcome**

Freeze the observed initial reference; separate every accepted image’s current angle from
displacement-selected hinge samples. Propagate initial/current uncertainty and vertical-model
residuals without inventing floor or calibration bounds.

| Primary candidate | Old light | New light | Old nominal | New nominal |
|---|---:|---:|---:|---:|
| First numerical hinge, source seconds | 51.3667 | 40.4833 | 39.5500 | 39.9667 |
| Delay from seed, seconds | 20.3667 | 9.4833 | 8.5500 | 8.9667 |
| First origin error, mm | 34.08 | 8.36 | 49.18 | 26.77 |
| Available hinge rows / 2,858 | 1,636 | 2,289 | 2,345 | 2,320 |
| Origin error p95 on each available set, mm | 31.23 | 3.23 | 26.23 | 18.97 |
| Calculated/conditional bound p95, mm | 600.17 | 1,819.15 | 921.86 | 1,736.54 |
| Bound within 1 cm, rows | 0 | 0 | 0 | 0 |

Angle p95 on common hinge rows improves about 0.438→0.0435 degrees light / 0.421→0.0428 nominal. No
origin bound reaches 1 cm; zero angles are operationally fresh at publication within 150 ms.

The maintained Jacobian replaces per-point `[I,-skew(x)]` assembly with direct gradients/cross
products. Median complete refinement cost falls 15.370→4.592 ms light / 15.573→4.735 nominal.
Jacobians, query/cost histories, poses, support, decisions and RNG match exactly in the tested CUDA
probes. **Retain the vectorized assembly and explicit geometry support semantics.**

**Limits and evidence**

Local assembly gains are distinct from complete service; instrumented pipeline subtraction is an
estimate, not measured operational latency. A failed nvcc-path startup is retained. Better
diagnostic geometry and cheaper refinement do not qualify the initial physical hinge, hardware
uncertainty, A3/A4 execution or contact.

Evidence: `outputs/evidence/b1/perception/p2p-geometry-jacobian-01/`, scalar source, retained
arrays, numerical geometry reports and paired CUDA checks. Original observations and tracker
controls remain unchanged.

## Evaluation and isolated performance

How do evaluation tolerance and isolated compute controls change full-window quality and cost?

Historical multi-object comparisons retain original 2,858-row openings, full denominators and three
fixed observed targets. Positional diagnostic bounds 10/15/20 mm each retain 5-degree rotation; they
do not change the 4 mm registration gate. Complete timing includes image frontend, P2P and
diagnostic work.

**Outcome**

Retain all-query TAPIR, Large/full-frame 480, four iterations/eight passes and SuperPoint for the
selected experimental path. Chunk 64 remains a historical narrow-10 mm comparator; larger query
blocks are not numerically equivalent. Isolated controls and decisions:

| Control | Decisive outcome | Extension decision |
|---|---|---|
| Chunk 256 | Median savings 8.73/11.40% light/nominal. | Light misses fixed 10% rule; preserve pilot. |
| All queries | Median savings 14.16/18.62%, all primary poses correct. | Extend both complete openings. |
| SAM2 Small | Light saves 7.86% with secondary 3/4 initialization refusals; nominal saves 22.44% but primary mismatch yields zero integration availability (seed mask IoU 0.363). | Reject; native completion cannot bypass initialization. |
| Crop 480 | Fixed 600×600 crop from original 960×600 image; complete median ~13.9% slower both conditions, light query peak 370→473. | Reject speed extension. |
| Crop 384, four iterations | Eight actual passes retained; median 9.2/15.9% slower. | Pixel reduction alone insufficient. |
| Crop 256, four iterations | Four passes (pyramid changes too); savings 7.31% light, -0.35% nominal. | No common extension. |
| Crop 384/256, two iterations | Four/two actual passes; savings 7.94/3.69% and 13.69/3.81%. | No common extension. |
| Crop 256, one iteration | One pass; median savings 12.79/5.85%, so original rule fails. About 20% p95 saving in both; nominal two poses exceed 10 mm, all pass 15/20 mm. | Separate prespecified >=15% p95 extension recorded in `full-admission.json`; median failure remains. |
| Simplified SVD | Median/p95 239/329 ms light, 306/407 nominal. Nominal accepts 483/600, loses 109, correct gap 1.383 s versus 16.7 ms; 15/20 mm availability 80.37% despite 100% conditional precision. | Reject continuity regression; no full extension. |

Complete p95 remains 553.79/644.39 ms, with zero timely complete observations; subtracting
diagnostic time does not meet 150 ms. Target transport exposes distinct lever-arm errors and assumes
original local coordinates—it does not evaluate actual A4 actions or complete A3 references.

Retired model/tracker/SVD variants are not maintained options. The later single-object frontend and
selected recipe belong to [Unified video frontend](perception-selection.md#unified-video-frontend) and [Selected development configuration](perception-selection.md#selected-development-configuration).

**Limits and evidence**

Availability retains missing/rejected/lost rows; precision is conditional on acceptance.
Full-angle/original-material/hardware/contact qualification is absent. Original travel ends at
63.7209 degrees. Model-only or stage-only latency cannot replace complete publication age.

Evidence: `outputs/evidence/b1/perception/p2p-performance-01/`, especially
`full-target-evaluation.json`, isolated compute comparisons, original target records and failed
variants. Historical executable source: `57ad483`; retirement `c01c3a1`.
