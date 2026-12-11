# Perception cost and optimization decisions

See [the maintained perception pipeline](../topics/shared-door-perception.md) for the current implementation. Each study below preserves its own evaluation conditions and evidence.

- [Cost of the selected pipeline](#cost-of-the-selected-pipeline)
- [Read-only TSDF inputs](#read-only-tsdf-inputs)
- [Deferred TSDF snapshots](#deferred-tsdf-snapshots)
- [Double buffering during TSDF rebuilds](#double-buffering-during-tsdf-rebuilds)
- [Official SAM3 compilation](#official-sam3-compilation)
- [RANSAC point buffers](#ransac-point-buffers)

## Cost of the selected pipeline

Which stages dominate ordinary service, mature rebuild tails and publication age in the unchanged
selected pipeline?

Diagnosis from `6b84b04` separates preserved serial/coordinator accounting, new isolated native
profiles, complete operational ingress and comparable producer contention. Selected models,
initialization, references, thresholds and policy remain fixed. Overlapping host/GPU stages and
percentile distributions are not summed as independent costs.

**Outcome**

On 2,915 isolated steady frames per condition, native service p50/p95/max is 118.9/151.4/739.6 ms
light and 104.2/140.9/596.1 nominal. Ordinary TAPIR is about 44 ms median; registration
preparation/RANSAC/scoring/refinement averages about 63/51 ms. RANSAC and SDF queries/refinement run
on CPU NumPy while TSDF fusion uses CUDA.

TSDF updates occur on only 16/9 steady frames, but late light rebuild reaches about 634 ms inside
740 ms native service. Retained history, full-volume downloads and CPU snapshot construction matter
more than kernel busy time alone. IPC includes serialization and copies, not only PCIe.

| Continuous recorded operation | Light, preserved | Nominal, new |
|---|---:|---:|
| Publications / replaced inputs | 234 / 4484 | 239 / 4479 |
| Steady publications / effective Hz | 185 / 3.79 | 201 / 4.28 |
| Service p50/p95/max ms | 222 / 595 / 703 | 215 / 308 / 350 |
| Acquisition-to-publication age p50/p95/max ms | 246 / 610 / 730 | 230 / 327 / 362 |
| Latest-slot wait p95/max ms | 0.021 / 51.9 | 0.021 / 102.9 |
| Steady publications within 150 ms | 0 / 185 | 0 / 201 |

Prioritize measured rebuild/snapshot cost and ordinary SAM3/TAPIR/registration while preserving
quality at actual processed ingress. This page diagnoses costs; it implements no optimization.
Separate [TSDF](#read-only-tsdf-inputs), [compiler](#official-sam3-compilation) and
[RANSAC](#ransac-point-buffers) studies own their rejected adoption decisions.

**Limits and evidence**

Isolated P2P excludes SAM3 and is not complete latency; diagnostic serialization overlaps measured
stages. Live renderer and producer contention are separate from timing-induced tracking histories.
No clock here establishes 150 ms useful availability, material recovery, hardware, action/contact or
policy qualification.

Evidence: `outputs/evidence/b1/perception/sam3-p2p-cost-20261014/`, native/operational summaries,
full stage/transfer profiles, CUDA timelines, contention controls and original failures. Git:
diagnosis `9b94978`.

## Read-only TSDF inputs

Can avoiding readback of six read-only CUDA arguments reduce TSDF rebuild tails without altering
tracking or failure behavior?

Candidate `ae3bcec` against `9b94978` changes only argument-transfer handling. Both complete
3,217-frame fixed-input CUDA histories compare volumes, queries, poses and decisions; continuous
timed ingress is scored separately. Original models, references, native ordering and thresholds stay
fixed.

**Outcome**

Both fixed histories match exactly. Transfer volume decreases, but transfer savings are small,
rebuild/service benefit is inconsistent and timed-ingress quality is mixed. An unrelated SAM3 stall
and changed processed histories cannot be credited to TSDF transfer optimization.

**Reject adoption as a rebuild-tail optimization; restore the baseline.** Residual cost is dominated
by full-volume downloads, snapshot construction and allocation/filter work. Any future removal must
preserve partially completed failure state and same-frame queries.

**Limits and evidence**

Every completed-run refusal, outlier, lost tail and regression remains. An exporter-only failure was
repaired without discarding its log. These comparisons do not qualify 150 ms publication, material
identity, hardware or contact; exact transfer equivalence is distinct from timed operational
benefit.

Evidence: `outputs/evidence/b1/perception/tsdf-readonly-20261014/`, with executable probes,
fixed/timed summaries, residual profiles and original failed runs. Git: implementation `ae3bcec`,
rejection `1f9cb20`. The separate [snapshot audit](#deferred-tsdf-snapshots) tests the next
hypothesis.

## Deferred TSDF snapshots

Can materializing CPU TSDF snapshots only on rebuild return remove repeated copies without changing
successful or failed-state queries?

Against `1f9cb20`, a local subclass defers snapshot construction while preserving native integration
order, argument handlers, weights, grid and filters. Captured light/nominal rebuilds contain 17/six
integrations. One warmup and three alternating CUDA pairs per condition compare full arrays,
metadata and signed queries; refusal/error cases examine actual worker reentry.

**Outcome**

Success-path outputs match exactly. Median rebuild time falls 650.2→281.7 ms light (56.7%) and
468.5→268.9 ms nominal (42.6%). Snapshot downloads/allocation/copies dominate the removable host
cost; these are local event measurements, not complete-provider gains.

A failed in-place integration changes the last retained CPU snapshot and the next actual worker
queries. Final-only materialization therefore fails the error-state contract despite the
successful-path speedup.

**Reject adoption.** Production stays at the restored baseline. Complete fixed-input and
timed-ingress replays remain closed; adopted savings are zero. A successor must preserve the last
completed state across a partial write.

**Limits and evidence**

The 34 completed local cells include timed pairs, warmups, profiles and 16 refusal/error cells;
failures remain preserved. The externally removed original worktree is not a source of recoverable
ignored payloads. Current preserved evidence contains the reproduced local checks, not a new full
quality/freshness qualification.

Evidence: `outputs/evidence/b1/perception/tsdf-snapshot-20261014/`, including `local_rebuild.py`,
`local-summary.json`, `worker-reentry-summary.json`, `completion-audit.json` and captured volumes.
Git: audit `f960c2f`, completed decision `99fa48e`. See [Read-only TSDF inputs](#read-only-tsdf-inputs) and
[Double buffering during TSDF rebuilds](#double-buffering-during-tsdf-rebuilds).

## Double buffering during TSDF rebuilds

Can two reusable CPU snapshot pairs retain successful/failure-state semantics and produce a useful
operational rebuild saving?

The recovered-source candidate uses a spare TSDF/color pair, publishing only complete arrays and
restoring scratch destinations in `finally`. Fixed-input, error-state, repeated-memory and four
timed-provider gates are independent. Local/full correctness milestones are `cc920dd` /`806976e`;
memory and adoption criteria are `a633202`.

**Outcome**

Exact local/full and repeated-memory gates pass. Captured rebuilds improve 35.2% light / 28.8%
nominal with bounded temporary memory.

Timed ordinary service/age p95 worsens 1.6%/1.2% light and 6.6%/5.8% nominal. Nominal correct 20 mm
target counts fall from 195/194/194 to 163/163/162 of 2,858 opening captures; native losses rise
0→27 and final-five-second correct counts fall 23→3 per target. Light quality improves but retains
52 native losses and almost no final correct support. The nominal buffered history has no post-seed
expansion, so its shorter maximum does not measure an optimized rebuild.

**Do not integrate the prototype.** Keep the maintained TSDF baseline: local savings and numerical
equivalence do not satisfy the predeclared operational benefit/quality requirement.

**Limits and evidence**

Original worktree removal lost earlier raw local/interrupted prefixes; source/session extracts
survive in `recovery.json` /`original-tmp/`. Original reported 388/426-frame interruptions are not
preserved raw measurements. The later seven-cycle RustDesk-interrupted memory attempt is retained.
Timed seeds/history differ, so quality changes do not prove an arithmetic defect. No
hardware/contact or indefinite stability qualification follows.

Evidence: `outputs/evidence/b1/perception/tsdf-double-buffer-recovery-20261015/`;
`complete-summary.json`, `operational-summary.json`, `continuation-operational-detail.json`,
`decision.json`, recovered sources and per-run quality/reset records. Final decision: `85b5719`.

## Official SAM3 compilation

Does the official SAM3 compiler improve the selected pipeline while preserving downstream quality?

Candidate `7d864fe` uses official `compile=True` against eager baseline `85b5719`. Test compiler
compatibility, sparse frontend costs/masks and downstream poses with identical arrived inputs and
native initialization. Models, selected recipe and five-inlier/4 mm gates remain fixed; internal bit
equality was not an acceptance requirement.

**Outcome**

All seven official components compile with stable graphs. Sparse SAM3 time improves approximately
19.3% light / 16.7% nominal, but masks and downstream target accuracy/availability and native loss
regress even with shared native initialization.

**Reject adoption and restore eager SAM3 and the TSDF baseline.** The pilot quality gate closes the
planned complete fixed-input and timed-ingress comparisons. Compiler compatibility is established;
no new complete publication-age or frequency result is claimed.

**Limits and evidence**

Foreign-compute prefixes (109 eager / 99 compiled frames) are retained; only incomplete cells were
restarted. Full models, original masks, quality regressions and initialization audits survive. No
hardware, freshness, A3/A4 or contact qualification follows from compiler success.

Evidence: `outputs/evidence/b1/perception/sam3-compile-20261015/`; `compiler-audit.json`,
`pilot-summary.json`, `pose-summary-commonseed.json`, `residual-cost-estimate.json`, `decision.json`
and saved candidate patch. Git: candidate `7d864fe`, decision `fa36656`.

## RANSAC point buffers

Can precomputing immutable point pools reduce registration cost without changing RANSAC decisions or
complete-provider quality?

Candidate `dd2f0ae` against `fa36656` preserves all 100 four-point draws, weighted SVD, degeneracy
checks, first-wins ties, five inliers/4 mm and refit rejection. Paired CPU checks cover 296 saved
comparisons and 32 boundary/error cases; full CUDA checks cover both 3,217-input histories. Four
continuous timed runs then retain all 4,718 arrivals per run.

**Outcome**

All paired fields, decisions, traces and final NumPy RNG states match exactly. Local median RANSAC
reductions are 14.62% light / 15.18% nominal, saving 4.202/2.896 ms. Fixed-native service saves
about 3–4 ms; all three target counts and losses are unchanged.

Timed provider service/age does not improve consistently. Light target-0 correct 20 mm counts fall
142→42 of 2,858 opening captures, with accepted precision 97.26%→39.62%; native losses are 68→48,
showing that fewer losses do not establish useful support. Nominal correct counts improve slightly,
while publication-age p95 remains about 294 ms. No steady output meets 150 ms among 819 outputs.
Changed initialization and sparse histories prevent attributing every quality difference to
arithmetic.

**Reject default adoption.** Maintained/native registration is restored byte-for-byte; SAM3 eager
and TSDF baseline remain selected. Local equivalence and savings do not establish complete-provider
benefit.

**Limits and evidence**

Three interfered prefixes (392/314 light, 2,798 nominal frames) remain separate. Valid fixed/timed
runs consume 27.15/6.09 minutes; interrupted active spans add 7.54 minutes. No favorable repeat or
threshold change was used. Sampling does not establish indefinite memory stability, hardware,
material identity or contact qualification.

Evidence: `outputs/evidence/b1/perception/ransac-buffers-20261015/`, especially `correctness.json`,
`fixed-summary.json`, `operational-summary.json`, `compact-summary.json`, `decision.json` and saved
candidate sources. Git: `dd2f0ae`, `b5d0f69`, final `24a2aa7`.
