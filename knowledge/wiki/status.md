# Project status

AlexDoor-XAS runs fixed-base Purdue Alex003 door manipulation in simulation. The frozen B1 corpus contains 32 qualified doors across 12 families, split into 19 training, six development and seven sealed test identities. Standard engineering collection and door qualification use native Steel/Warp. D4 uses the same native solver with OVRTX for observed collection and supports bounded Warp components. The source checkout also supports recorded perception diagnostics, observed teacher collection, dataset preparation, ACT/Diffusion training, checkpoint replay and evaluation. [[topics/system-architecture|Workflows and consumers]]

| Question | Measured outcome |
|---|---|
| Can the observed teacher complete whole cycles with variation? | **17/36 training conditions qualified** across four doors. D1 achieved 8/9 and D2 9/9. D3 and D4 each remain at 0/9. [[experiments/observed-cycle-collection]] |
| Can a sensor-driven A1 demonstrator supply complete training episodes? | **0/83 completed teacher reports qualified**, including 64 independently scored. Five of six D2 settling trials exceeded the required opening, but the longest hold among them was 0.58 s. The first two trials of the gentler controller stopped during early push. The earlier strongest trial reached 47.73° with a 4.45 s commanded hold and at least 1.79° of drift per three seconds. Current comparisons test a gentler response to observed force during settling. [[experiments/policy-pilot-results#Sensor-only A1 simulation]] |
| Can a learned controller finish the task? | The audited temporal ACT-A1 campaign achieved **0/22 full learned completions**, including 0/2 normal starts at the selected 61k checkpoint. [[experiments/policy-pilot-results]] |
| Did guarded D4 Steel execution stop safely? | The second nominal stopped during push when load estimation lost measured planar support. Its safety stop passed. The task and demonstration both failed. [[experiments/observed-cycle-collection]] |

## Open work

D3 remains gated on moving-panel translation. The raised-trim correction gave at most 2.61 mm of midpoint error on measurable samples from a separate trajectory recorded under two lighting conditions. It refused both target crossings and all 30 held samples. A competing raised edge could also supply a confident wrong match. The measured uncertainty failed finite finger and stop coverage on the original three candidate layouts. Test material identity at first acquisition and localization under gripper occlusion before another nominal. [[experiments/observed-cycle-collection#Independent D3 views and material identity]]

D4 needs continuous observed push through the previously failing windows, separation during full-angle release, stabilization and independent stopping. A bounded native OVRTX run preserved all 601 early motion admissions and reduced approach-through-early-push wall time from 16.86 to 14.87 minutes. Both stop intervals passed. The earlier operator-stopped nominal remains the longer OVRTX observation at 1.355°. [[experiments/observed-cycle-collection#D4 collection timing]]

General A3/A4 perception and contact admission, a matched Phase 6.2 dataset and the Phase 7 comparison remain open. The sensor-only A1 campaign is collecting simulated demonstrations. Training awaits a complete admitted cycle. The sealed test set remains closed. Physical robot execution has not been qualified. [[implementation_phases/phase-6-perception-actions-and-demonstrations|Phase 6]] · [[implementation_phases/phase-7-training-and-generalization-evaluation|Phase 7]]
