# Preserved evidence

Preserve selected results, baselines, distinct failures, diagnostics and their
interpretation here. Payloads remain local and ignored by Git. Relative paths
below start at `outputs/evidence/`.

## A1 and observed collection

| Local directory | Contents and interpretation |
|---|---|
| `a1-full-act-20261209/` | The `a1-simulation-baseline-r13/` archive, restoration information and presentation media. `revision13/final-review/` pairs trial scores with the prior frozen run. [Results and archive identity](../../knowledge/wiki/experiments/a1-full-act.md) |
| `a1-sensor-policy-20261201/` | Staged policy bundles, learned weights and calibration. [Staged controller study](../../knowledge/wiki/experiments/a1-contact-plateau.md) |
| `a1-development-20261209/` | Original development comparison and separate diagnostic follow-ups. [Archived evaluator](../../knowledge/wiki/topics/b1-policy-pilot.md#archived-development-pilot) |
| `act-a1-complete-cycle-20261026/` | Final teacher collection allocation, qualified sources and negative outcomes. [Whole-cycle evidence](../../knowledge/wiki/experiments/observed-cycle-collection.md) |

The trained checkpoints and raw observations require local storage or a
separately supplied archive. Retain original scores and failures alongside
reassessments. Git can recover historical source and launch scripts only.

## Perception evidence

`b1/perception/` consolidates completed perception experiments under their
original run names, including `geometric-*`, `operational-tracking-*` and the SAM3
video comparison. Retained records include protocols, corrected per-door scores,
initial/interrupted failures, source revisions and decisive images. Corrected aligned
component scores supersede the original offset scores. Reports retain their original
content. Interpret embedded execution paths using the prefix relocations in
`b1/perception/cleanup.json`; maintained local readers use the current layout.
This inventory also records payload removals and preserved recording headers.

The local `cleanup.json` inventory records retired models, relocated payloads,
preserved headers and the canonical copies of shared registration traces.
Keep relative symlinks intact. See the [perception findings](../../knowledge/wiki/experiments/b1-perception-findings.md)
for the distinction between component measurements and full qualification.

`b1/perception/operational-scan-diagnosis-01/` preserves the corrected 6.0B static
reconstructions and human-reviewed region evidence. Final per-case records use
`final/<asset>/<condition>/final-report.json`; duplicate reports were removed.
`operational-contact-readiness-01/` preserves finite mesh-band support and endpoint
IK comparisons. Human local-role confirmation, geometry and reachability remain
distinct from motion identity, continuous collision and loaded-control qualification.

Point2Pose offline attempts retain an incremental `frames.jsonl` and separate
native/integration coverage, capture-time errors, losses/recoveries and
initialization outcomes. Their 60 Hz schedule never depends on compute latency;
the operational 150 ms deadline is not an offline scoring criterion. Existing
operational attempts remain distinct. All outputs remain local and ignored.

`b1/perception/point2pose-offline-60hz-01/` is stopped on user request after 4,216
rows in its first attempt. Its original frame records, 502 unprocessed rows,
11 unstarted attempts and full expected-frame counts are preserved. Its read-only
4–10 s audit and plot localize drift to native frontend output and distinguish
verified frame/composition contracts from open registration hypotheses.

Prepared assets remain under `datasets/doors/b1/`. Qualification and Purdue runtime
verification normally remain under `~/.cache/alexdoor-xas/`. The selected perception recipe
has no general qualification release.

The selected recipe's original and failed runs remain under `p2p-sam3-selected-01/`
and the earlier experiment roots. `p2p-sam3-residual-02/` retains same-ID image
pairs and trajectory-stage figures for future material correspondence checks.
Do not delete `p2p-sam3-followup-01/hull_evaluator.py` or
`p2p-performance-01/full-target-evaluation.json`: later diagnosis depends on them
and the prepared collision geometry. Historical source alone cannot restore
these ignored inputs, traces or models.

The `p2p-cleanup-20261008/`, `consolidation-20261008/` and
`model-cleanup-20261008/` directories under `b1/perception/` preserve bounded
CUDA comparisons, including the original failed wall-clock comparison.
`consolidation-imports-20261008.json` maps migrated reader imports. Retired
launchers require their recorded source revision.

## Linked checkout relocation

The November 23 integration preserved the policy-pilot and D3 evidence under their corresponding `outputs/` paths in the Desktop checkout. Machine-local files with conflicting names, the original policy-pilot patch and the exact source-to-destination map are in `worktree-local-20261123/`. Use `relocation.json` to resolve an old checkout path. For frozen protocols that embed absolute paths, make a working copy for a new run and replace only the relocated prefixes. Keep the original receipts with their acquired paths.

## ACT evidence on workstation DATA

Mount `/media/pacquadr/DATA` to use the completed ACT results. The checkout's
`act-a1-complete-cycle-20261026/remote-results/` link points to
`/media/pacquadr/DATA/AlexDoor-XAS/evidence/act-a1-complete-cycle-20261026/remote-results/`.
The original host and run names are preserved. On the workstation,
`outputs/generated/storage-reclaim-20261123/REPORT.md` lists the files needed
for replay and evidence custody.

All 59 `act-a1-diverse-20261019/cold-hdf5/<case>/` directories hold an
`episode.measurements.hdf5.zst` archive with native measurements, calibration,
capture timestamps and metadata. Continuous RGB-D has been retired from this
cold collection. All 59 cold cases have had their saved visual snapshots
removed from the workstation. Three original `data-verification.json` reports
list the 25 online observations that passed comparison with the offline inputs.
On the workstation, `outputs/generated/cold-act-retention-20261123/visual-snapshots.csv`
records their filenames, digests, decision times and generations. Use the
decision time and generation to reconstruct the numerical observation from
the measurement archive. The original policy-input images are no longer
available for review.

To restore one file, run `zstd -d /path/to/ARCHIVE.zst -o RESTORED.hdf5` in a
working directory. Compare `sha256sum RESTORED.hdf5` with `sha256` in the
adjacent `ARCHIVE.zst.json`. For a measurements-only file, `original.sha256`
identifies the retired full recording. On the workstation,
`outputs/generated/cold-act-retention-20261123/cold-current.csv` gives the
current archive path and digests for all 59 cases. The adjacent
`RETIRED-PREPARATIONS.md` explains how to reproduce the numerical evidence
from the four retired image preparations. `PHASE-STARTS.md` gives the rebuild
instructions for the 18 saved states. Training and development inputs in the
retained ACT index remain directly readable in the checkout.

## Admitted October ACT snapshots

The 112 admitted cases in `act-a1-diverse-20261019/` keep their prepared HDF5
training inputs and raw recordings. Their 756 validated online observations
can be reconstructed from the prepared files at the recorded decision times
and generations. For the `train-3-D-dynamics-resistant` push, the repair
report also records the two ZIP checksum fields needed to reproduce the
damaged original from the corrected container.

On the workstation, run
`python3 outputs/evidence/act-a1-diverse-20261019/audit_online_containers.py`
to rebuild the selected containers in memory and verify their original hashes.
Use `--case CASE --output NEW_DIRECTORY` to write a case for inspection.
For the push repair, add `--include-original` to export both versions.
The campaign's `snapshot-retirement/REPORT.md` documents the cleanup and
`snapshot-retirement/snapshots.csv` lists each source and its disposition.

## Rebuilding historical prepared data

The workstation report `outputs/evidence/derived-storage-20261123/REPORT.md` covers
the 19 historical October ACT preparations and gives the recovery command for
the 15 that retain source RGB-D. The report also explains how to replay the
full dense data-pipeline benchmark from its indexed inputs and where to find
the small two-episode compatibility fixture.

Three older shared-pilot HDF5 files now read their arrays from the retained
`state-coverage-preparation/train/data/` files through relative virtual dataset
links. Keep those five training files in place for the 26k, 28k and 30k rounds.
