# Live audit snapshot — December 2, 2026, about18:15 EST

Host IESuper4. Worktree /home/jinwoo/adajepa-paper-b; branch research/paper-b-predictor-compatible; base b382b044e1288e3da70497e12dae257bce391282. audit_manifest.json records sources and checkpoint identities. Earlier GitHub status paragraphs are historical.

Completed: read-only audit; isolated S6 manifest and bounded runner;5 focused tests;12/12 frozen-predictor fits verified using completion markers and final10000-update metrics. S7 OFF remains complete (default90%,red74%). No independent joint training seeds completed beyond originalseed0 were identified in the active registry.

Running: Medium D0 GPU1 (epoch4), D7 GPU0 (epoch3), S7 GPU2 (epoch3). Queued C7/S0/C0. All3 GPU reservations occupied despite instantaneous0% samples. Only mutable model_latest checkpoints exist; no fixed5/10/15/20epoch checkpoints at this audit. No evaluation success claimed for Medium.

S6: no existing S6 model_5 checkpoint found in the active factorial output tree. Prepared output paper_b_s6_seed0/S6. Run attempt acquired no training budget: admission lease was occupied, returned ready_waiting_for_idle_gpu. No waiting daemon was added and no active training was interrupted. Run the documented command once a reservation becomes available; it rechecks locks and compute PIDs.

Unrun: pooled-TRAIN-color readout extension, Medium full checkpoint evaluation, additional corruption seeds, new joint training seeds and new S7/C7 fresh predictor fits. Design/preparation is not execution. No new deployment results were produced in this turn.
