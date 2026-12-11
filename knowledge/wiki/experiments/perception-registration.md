# Registration and reference renewal studies

See [the maintained perception pipeline](../topics/shared-door-perception.md) for the current implementation. Each study below preserves its own evaluation conditions and evidence.

- [Bounded global graph](#bounded-global-graph)
- [Isolated changes with the graph disabled](#isolated-changes-with-the-graph-disabled)
- [Preserving refit hypotheses](#preserving-refit-hypotheses)
- [Registration with alternative candidates](#registration-with-alternative-candidates)
- [Temporal support for reference promotion](#temporal-support-for-reference-promotion)

## Bounded global graph

Does disabling global optimized map/keyframe publication remove the observed spike without losing
complete-opening quality?

One original-seed CUDA attempt per light/nominal condition processes every 31–78.6167 s capture
(2,858 each). Graph-off retains keyframe creation, pending promotion, bounded replacement and TSDF
rebuilds. Original models, five-inlier/4 mm gates and the 120-reference active cap stay fixed.

**Outcome**

The nominal graph-publication spike is removed, but complete outcomes are mixed:

| Condition/system | Correct accepted poses | Inaccurate acceptances | Native-lost rows | Accepted point p95 / max, mm | Normal p95 / max, degrees | Conditional target p95 / max, mm |
|---|---:|---:|---:|---:|---:|---:|
| light / baseline | 2,276 | 35 | 531 | 7.79 / 22.37 | 1.18 / 6.22 | 15.38 / 48.28 |
| light / bounded | 2,250 | 541 | 65 | 15.43 / 45.17 | 1.20 / 5.17 | 16.66 / 23.18 |
| light / graph-off | 2,569 | 238 | 49 | 11.51 / 21.05 | 0.05 / 2.77 | 13.95 / 25.39 |
| nominal / baseline | 1,494 | 88 | 1,274 | 10.20 / 36.07 | 1.18 / 9.06 | 11.91 / 69.01 |
| nominal / bounded | 2,183 | 99 | 568 | 9.28 / 178.61 | 0.40 / 29.81 | 7.28 / 116.23 |
| nominal / graph-off | 2,004 | 58 | 794 | 8.15 / 27.52 | 0.05 / 10.71 | 10.54 / 80.78 |

Graph-off primary light quality improves while nominal terminal loss and conditional target tails
worsen. All 32 light / 50 nominal flag returns fail strict historical material-plus-pose recovery.
Light secondary inaccurate acceptances rise 3,355→4,534. No accepted graph-off pose has fewer than
five recomputed metric inliers, yet inaccurate poses remain.

**Retain this as an independent comparison, not a common replacement.** A constant voxel count does
not establish unchanged fused geometry; publication/map consistency and late correspondence/capacity
history remain separate mechanisms.

**Limits and evidence**

Actual CUDA active-state storage obeys the cap, but retained maps/keyframes/TSDF are separate costs;
native GPU peaks remain 7.78/9.61 GiB. Diagnostic p95 711/894 ms is not operational freshness.
Different lighting seeds, one camera/door and unrecorded travel beyond 63.7209 degrees prevent
broader qualification.

Evidence: `outputs/evidence/b1/perception/point2pose-bounded-no-graph-01/`; `controls.json`,
`comparison.json`, `impact-summary.json`, `history.json`, original traces and event/tail image
sheets. Git baseline `3430808`, ablation `1689623`.

## Isolated changes with the graph disabled

Which single changes improve support after the graph-off diagnosis without hiding complete-sequence
regressions?

Three independent variants—partial reference batches, 6 mm inlier threshold, native promotion
geometry check—each run one full light/nominal CUDA opening. All six attempts complete 17,148
original frames; original seed, masks, point order, 120-reference cap and unrelated controls remain
fixed. No combined variant is tested.

**Outcome**

The complete primary comparison uses all 2,858 captures per condition; correctness requires 1 cm and
5 degrees, with seed excluded from correct/error counts.

| Condition/system | Correct available | Inaccurate accepted | Native lost | Point p95, mm | Rotation p95, degrees | Accepted precision, % | GPU peak, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| light / original graph-on | 2,276 | 35 | 531 | 7.79 | 1.44 | 98.49 | 6.58 |
| light / bounded graph-on | 2,250 | 541 | 65 | 15.43 | 1.27 | 80.62 | 7.33 |
| light / bounded graph-off | 2,569 | 238 | 49 | 11.51 | 0.53 | 91.52 | 7.78 |
| light / partial batch | 2,450 | 407 | 0 | 11.89 | 0.84 | 85.75 | 8.41 |
| light / 6 mm | 1,495 | 1,362 | 0 | 20.67 | 0.50 | 52.33 | 7.84 |
| light / promotion geometry | 1,547 | 1,301 | 8 | 19.47 | 0.62 | 54.32 | 7.67 |
| nominal / original graph-on | 1,494 | 88 | 1,274 | 10.20 | 1.24 | 94.44 | 6.52 |
| nominal / bounded graph-on | 2,183 | 99 | 568 | 9.28 | 0.79 | 95.66 | 9.60 |
| nominal / bounded graph-off | 2,004 | 58 | 794 | 8.15 | 0.73 | 97.19 | 9.61 |
| nominal / partial batch | 2,484 | 373 | 0 | 12.30 | 0.48 | 86.94 | 10.41 |
| nominal / 6 mm | 1,518 | 1,337 | 2 | 22.10 | 0.61 | 53.17 | 9.91 |
| nominal / promotion geometry | 1,754 | 107 | 994 | 10.57 | 0.57 | 94.25 | 8.63 |

Partial batches improve nominal availability but cost precision; keep them as an explicit
experimental option, not evidence of a qualified common default. Reject 6 mm and promotion-geometry
activation: both worsen complete-condition outcomes. Saved audits show sampling/refit, reference
promotion and correspondence history interact; more pairs or fewer losses alone are insufficient. No
common tracking replacement is adopted.

**Limits and evidence**

Failed unbounded runs retain 1,506/2,239 missing suffix rows, CUDA OOM/TSDF refusals and original
resource counts. A NumPy serialization repair did not repeat inference. Single attempts, ideal depth
and different seeds do not isolate lighting or qualify hardware, original-material recovery,
contact, freshness or a full A3/A4 reference.

Evidence: `outputs/evidence/b1/perception/point2pose-isolated-improvements-01/`, `controls`,
correspondence/RANSAC/promotion/pixel audits, full candidate/memory reports and
`full-sequence-comparison.png`. Git: `fac02e5`, `4c6dc25`, `29f194b`, `c919ea8`.

## Preserving refit hypotheses

Does retaining a supported RANSAC seed when its own refit loses support improve the bounded
graph-off tracker?

Isolated candidate `96c0943` revalidates the seed at unchanged five-inlier/4 mm gates. One complete
light/nominal CUDA attempt processes all 2,858 original captures per condition with the original 31
s seed; no partial-batch combination or tolerance variant is tried.

**Outcome**

Light correct 10/15/20 mm counts regress from 2,569/2,776/2,805 to 2,183/2,547/2,564; native losses
rise 49→280, accepted position maximum 21.05→63.56 mm and longest correct absence 0.183→0.967 s.
Nominal improves to 2,215/2,285/2,308 correct poses and 546 losses versus 2,004/2,047/2,052 and 794,
but accepted 10 mm precision falls 97.19%→95.85%.

All 5,716 CUDA rows complete. Returned transforms match their recomputed residuals/support; a
mechanically consistent cluster may still be wrong. The original nominal tail contains both missed
supported hypotheses and later inadequate correspondence support. Jump refusals include correct and
incorrect candidates, so blanket removal is unjustified.

**Reject default/common adoption and combination with partial batches.** Preserve the nominal
benefit and light regression; do not widen thresholds or reduce required inliers. The implementation
is retired.

**Limits and evidence**

Every positional correctness bound also requires 5-degree rotation; seed errors are excluded while
schedule denominators remain complete. Original motion ends at 63.7209 degrees, not 90.7. One
attempt per condition does not establish repeatability. Proposed current-support/material recovery
checks remain unimplemented and do not authorize another campaign.

Evidence: `outputs/evidence/b1/perception/point2pose-refit-hypotheses-01/`, especially
`comparison.json`, complete traces, memory/return audits and saved-tail enumeration. Git: `96c0943`
/`57ad483`, retirement `c01c3a1`. See [Isolated changes with the graph disabled](#isolated-changes-with-the-graph-disabled).

## Registration with alternative candidates

Can registering the selected candidate every frame and alternatives periodically reduce cost while
retaining complete-sequence quality?

Historical `a8d0470` registers alternatives every nine processed frames, expanding on selected
support failure. Deferred poses are frozen/unavailable and do not grow maps or refresh support. Four
601-frame pilots precede four complete 2,858-frame CUDA comparisons. Original initialization,
graph-off/partial-on controls and five inliers/4 mm remain fixed.

**Outcome**

Pilots have 600 correct nonseed poses each and median request savings of 37.66% light / 36.01%
nominal. Complete attempts retain all 11,432 scheduled frames and reproduce the all-registration
reference exactly.

| Condition / schedule | Correct / wrong accepted | Accepted precision | Correct availability | Position p95 (mm) | Rotation p95 (degrees) | Longest correct-pose gap (s) |
|---|---:|---:|---:|---:|---:|---:|
| Light / all | 2,450 / 407 | 85.75% | 85.72% | 11.89 | 0.835 | 0.250 |
| Light / selected | 2,752 / 105 | 96.32% | 96.29% | 9.05 | 0.349 | 0.067 |
| Nominal / all | 2,484 / 373 | 86.94% | 86.91% | 12.30 | 0.476 | 0.317 |
| Nominal / selected | 1,785 / 1,072 | 62.48% | 62.46% | 13.70 | 0.329 | 1.683 |

The full nominal tail from 70 s regresses 325→30 correct poses out of 518 despite a lower position
maximum. Scheduling changes shared RNG, reference/map histories and later support; alternatives are
not unchanged backup estimators. **Reject common adoption and retire the schedule.** Current runtime
rejects its activation.

**Limits and evidence**

Correctness is relative zone position ≤1 cm and full rotation ≤5 degrees; the seed stays in the
2,858-row availability denominator but is excluded from errors. Nine processed frames represent 150
ms only in dense 60 Hz replay. No sparse/live scheduling, material recovery, A3/A4 or contact
qualification is established.

Evidence: `outputs/evidence/b1/perception/p2p-selected-registration-01/`, original protocols/traces,
per-candidate audits and `full-comparison.png`. Git: `a8d0470` /`57ad483`, retirement `c01c3a1`. See
[Observed geometry and the SDF Jacobian](perception-geometry.md#observed-geometry-and-the-sdf-jacobian).

## Temporal support for reference promotion

Can independent observed body motion distinguish new moving-object references from static-world
points before native promotion?

One chronological saved-data criterion uses confirmed-before-birth body pairs and background RGB-D
camera fits, excluding pending points, native published pose and evaluator truth. The unchanged
three-good-observation rule and 15-acquisition TTL provide a 0.25 s deadline. A residual budget with
4 mm endpoint terms and measured pixel/fit errors gives about 6.26 mm tolerance; hypotheses must
separate by more than twice that value.

**Outcome**

**Reject activation under the existing waiting/observation budget.** All 637 light / 412 nominal
births remain indeterminate: zero body promotions, zero confidently static exclusions and zero
informative decisions. Maximum measured separation is 4.242/5.921 mm; even evaluator-only exact
motion reaches only 6.801/6.833 mm, below the approximately 11.4 mm tolerance floor. Repairing
camera fitting alone cannot pass this fixed-budget criterion.

Withholding renewals removes all useful moving support: median eligible points fall 40→1 light /
32→2 nominal; 68.37%/62.60% of the 2,858 opening captures have fewer than five pairs, and both
final-five-second pools are empty. This is a projection with saved native retirement, not a modified
tracking trajectory. Expiry occurs at the first capture beyond the deadline (266.667 ms here).

The diagnostic implementation/tests are retired; no runtime option or CUDA correction was activated.
Keep the selected pipeline and its original target results.

**Limits and evidence**

Attempts 1/2 retain evaluator failures and native-count mismatches; the final evaluator repairs them
without changing parameters or retrying inference. Offline added-compute p95 is 37.2/27.8 ms per
capture, excluding acquisition/export. This conditional failure does not rule out every temporal
method and establishes no material, freshness or loaded-control qualification.

Evidence: `outputs/evidence/b1/perception/p2p-temporal-renewal-20261009/`; final `attempt-3/`,
`analysis.json`, `support-and-cost.json`, stationary/observability controls and original target
records. Baseline `9cb0a17`; rejection `6b84b04`; historical diagnostic source `24a2aa7`.
