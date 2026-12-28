# PushT renderer and planner audit

![Initial and goal observations for the same task](contact.png)

The native PushT color override accepts hex bytes directly. No planner or simulator source edits were required. The upper and lower rows show task 0 start and goal. The light green overlay and blue agent are preserved. At 512 pixels, interior RGB was checked against the requested bytes and differences against Default were confined to the projected block polygons dilated by three pixels for antialiasing. This footprint test covers the common start, first feedback and goal. The native planner uses 224 pixels.

For each of 50 historical segments, six environments replayed identical float32 controls from matched initial states with the native seed and shape. All physical states, velocities, proprioception, contacts and done flags agreed exactly. An initial strict reward test detected a floating difference of about 5.55e-17 in coverage. Reward uses the predeclared float check (atol 1e-6, rtol 1e-5). Shapely emitted an intersection warning during replay. Returned rewards passed the comparison. Archived Default and Red images matched at both endpoints. images.json records ordered RGB array hashes for every condition. The runner uses a separate directory per cell. No image cache is shared across runs. The full manifest key binds the renderer hashes, task identities, checkpoint, planner, seed and RGB. Validation recomputes each endpoint hash.

The pilot task list hashes sorted-key JSON of the ordered task metadata. The historical physical fingerprint hashes concatenated little-endian float64 arrays state_0 and state_g with shape 50 × 7 each. Their distinct digests are shown in [validation.json](validation.json). The reference audit checked both independently and matched the source segment, offset and task RNG. The historical references were reconstructed from task traces and matched to both archived tables.

## Planner

All 36 resolved Hydra configs matched the respective Red config with color replaced. The output path is passed to Hydra separately. Native CEM uses horizon 25, execute 5, 200 proposals, 30 elites, ten iterations, maximum 20 replans. The final predictor layer receives one Adam update at 0.0005 with recent-five replay. The original encoder stays frozen. Native AdaJEPAMPCPlanner.plan resets weights, replay buffers and paired episode RNG on each sample. The trainer builds the optimizer inside finetune. MPC resets the plan and each task has its own simulator. Fresh processes isolate cells.

CPU checks used one task and one replan with all CEM iterations. Only for CPU smoke tests, the encoder processes one copy when all 200 input images are byte-identical, then expands the output. The controller runs normally in production. Smoke tests check finite costs, actions and adaptation losses, restored parameters and requested RGB on initial, goal and feedback inputs before adaptation. None count toward deployment.

For S7 seed 0 task 0, two CPU runs using regenerated and archived Red images matched on 2,000 costs, feedback loss, action RMS, update loss and post-update loss. The archive contains the latter four trace values without per-candidate costs. The CPU trace differs from the archived GPU trace beyond tolerance. For example the action RMS was 0.847641 versus 0.851768. Hardware, numerical execution and the CPU shortcut differ. The cause is unresolved. [Trace values](parity.json) follow the order above. The first extension worker checks an unmodified native GPU forward pass and one adaptation step against the archived four numbers before any of the 28 new cells. A discrepancy prevents extension scoring and saves four36_trace_difference.json for investigation. Original pilots run independently under the unchanged prior registration. No retuning or replacement of historical scores.

## Reproduce on the server

```bash
cd ~/adajepa-paper-b/docs/research/four36_20261228_0651
cpu=../replication_20261227_2156/cpu
"$cpu" "$PWD/check.py"
"$cpu" "$PWD/render.py"
for m in Red D7 S7 C7; do "$cpu" "$PWD/smoke.py" "$m"; done
"$cpu" "$PWD/reference.py"
"$cpu" "$PWD/offline.py"
"$cpu" "$PWD/analysis36.py"
"$cpu" "$PWD/report.py"
"$cpu" "$PWD/verify.py"
```

The synthetic analysis test exercises the full matrix and compares seed 0 estimates and intervals with the untouched combined.py. Raw production cross-checks run again once pilot results exist. The GPU test is restricted to the existing scheduler lease.
