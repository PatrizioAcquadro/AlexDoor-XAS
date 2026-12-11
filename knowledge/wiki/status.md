# Project status

**December 11, 2026 · Purdue Alex003 · Simulation**

A single action chunking transformer (ACT) controlled all seven right-arm
joints through approach, push, withdrawal and settling on two training
doors. **It completed 15 of 20 ordinary starts** with sensor confirmation.
This establishes repeatability on familiar doors in synchronous simulation.
Generalization to unseen doors is still the central research question.

[Wiki index](index.md) · [Run the software](../../README.md) · [Development milestones](log.md)

## What the evidence supports

| Study | Outcome | Scope |
|---|---|---|
| [Frozen revision 13](experiments/a1-full-act.md) | D1 **6/10**, D2 **9/10**. All 20 trials passed both stop checks. No teacher commands or recorded physical violations. | One ACT, two reset seeds, five starts per door at 90% light. Success required retained opening, unloading, clearance and settling. The separate matched loaded-hold score is unavailable. |
| [Earlier staged A1 controller](experiments/a1-contact-plateau.md) | **7/11** on D1/D2. The same December 6 controller scored **0/6** on development doors, with five failures and one unavailable case. | One seed. Later modified controllers completed two diagnostic cases. These results do not measure revision 13 transfer. |
| [Observed teacher collection](experiments/observed-cycle-collection.md) | **17/36** whole cycles qualified. D1 8/9, D2 9/9, D3 0/9 and D4 0/9. | Thirteen ordinary and four recovery conditions. This is demonstration coverage. |
| [Qualified door corpus](implementation_phases/phase-5-door-corpus-and-qualification.md) | **32 doors in 12 families**, split 19 training, six development and seven sealed test identities. | Simulated expert qualification establishes task feasibility. Families stay within one split. |

Revision 12 also physically finished 15 trials but recognized only 12.
Revision 13 recovered the three missed finishes. Two earlier failures
passed and two passes regressed. The aggregate physical result stayed
unchanged. The [paired results and failure analysis](experiments/a1-full-act.md#revision-13-results-and-first-divergences)
preserve each case.

## What runs today

The [software](topics/system-architecture.md) prepares and qualifies doors,
records head RGB-D and robot feedback, evaluates observed contact, builds
datasets, trains ACT and Diffusion models, and replays checkpoints. Standard
collection and qualification use Steel with Warp. D4 observed collection and
the frozen A1 study use Steel with OVRTX. PhysX supports commissioning and
pilot diagnostics. A checkout includes door records and software. Simulator
assets, model weights, recordings and [frozen evidence](../../outputs/evidence/README.md)
are provisioned separately.

## Open issues and next work

1. **Resolve the five revision 13 failures.** Two D1 pushes lost support and
   two D1 finger sweeps lacked verified clearance. D2 lost material tracking
   before settling. Compare the time-aligned traces with matched successes.
   [Live inspection can vary](experiments/a1-full-act.md#replay-and-live-repeatability)
   even when recorded policy requests replay exactly. Check the initial contact
   estimate before attributing changes to camera cadence, pacing or withdrawal.
2. **Establish transfer.** Evaluate any new controller on declared development
   cases with independent references. Longer approaches, material tracking
   and wrist alignment limited the [earlier transfer study](experiments/a1-contact-plateau.md#diagnosing-the-six-door-frozen-pilot).
   No revision 13 development score is available.
3. **Complete observed teacher coverage.** D3 needs reliable material identity
   and moving-panel translation under occlusion. D4 needs continuous support,
   full-angle separation and stabilization. Its guarded stop and bounded
   components did not qualify a cycle. See [D3 and D4 evidence](experiments/observed-cycle-collection.md).
4. **Finish the matched benchmark.** A3/A4 need qualified observed geometry
   and contact admission. The matched [Phase 6 dataset](implementation_phases/phase-6-perception-actions-and-demonstrations.md)
   and [Phase 7 comparison](implementation_phases/phase-7-training-and-generalization-evaluation.md)
   of four action spaces and two model families remain open.

The seven test doors remain sealed. Synchronous execution does not establish
real-time perception and control deadlines. There is no qualified physical
robot execution.
