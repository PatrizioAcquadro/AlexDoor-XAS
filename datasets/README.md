# Datasets

## Door identities and preparation

[The corpus manifest](doors/b1/corpus.json) assigns all 32 qualified doors
to families and splits. Git tracks the candidate, recipe and preparation
records. Source geometry, prepared simulator assets, attempts and expert
verification caches stay local. Run `python scripts/verify_door_corpus.py`
to validate the tracked records. See [Phase 5](../knowledge/wiki/implementation_phases/phase-5-door-corpus-and-qualification.md)
for preparation, qualification and evidence checks. Use the manifest’s
family assignment for all episodes.

## Recordings and learning inputs

`recordings/b1/` holds ignored recordings, calibration and policy data.
The 50 episodes in `perception/engineering-v2/` support static inspection and
train/development qualification studies. They are engineering recordings.
The matched Phase 6.2 training dataset is still pending.

- [Recording, inspection and storage](../knowledge/wiki/topics/shared-door-perception.md#recording-inspection-and-storage)
  covers collection and resume behavior.
- [The dataset guide](../knowledge/wiki/topics/episode-and-dataset-contracts.md)
  describes the recording format, masks, normalization and sampling.
- [A1 experiments](../knowledge/wiki/topics/full-task-a1.md) use separately
  reviewed data. See the [evidence guide](../outputs/evidence/README.md)
  for results and recovery instructions.

The earlier `engineering-v1`, `inspection-pilot-01` and `inspection-tallest-01`
payloads were retired. Under `outputs/evidence/b1/perception/`, `cleanup.json`
records removals and `superseded-recording-headers-20261002.json` preserves
53 headers with calibration and metadata. Git cannot restore ignored payloads.
