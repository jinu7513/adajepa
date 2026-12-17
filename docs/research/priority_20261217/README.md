# Paper B • scheduling amendment, December 17

[Analysis amendment](AMENDMENT.md) · [Frozen before/after and dependencies](dispatch_snapshot.json)

At 01:22 EST all three training processes were still advancing. The new joint manifest is installed and three detached handovers are waiting behind the existing exclusive admission locks. The snapshot records eligibility, not observed future launches. The overnight and reviewer status files retain their legacy views until P50 finishes and the old scheduler releases admission.

## Dispatch

The two joint lanes take S6 and C0 seeds 1 then 2 respectively, C6 and D6 seed 2, C5 and D5 seed 1, C4 and D4 seed 2, then C5 and D5 seed 2. Once a lane drains it can take remaining unlocked priorities from its peer. The shared tail remains S0, C2, D2, C3, D3, C1, D1 for seed 1 then seed 2. The original locked trainer, data split and epoch selection checks remain. S6 uses the native direct trainer with no probability patch. Hydra composition matches the seed-0 settings after accounting for seed, derived color seed and run identity. The original 28 repeats plus two S6 fits complete a target of 57 epoch-5 cells including the existing 27 outside this queue. At verification 29 files existed.

GPU 0 now has one ordered policy combining both manifests. Eligible replication deployments precede longer dispatches at boundaries. C6 seed 1 is ready. P50 retains its diagnostics and adaptive evaluations. C7-SG with diagnostics and C7-ref precedes S7-SG with diagnostics and S7-ref, then P23 (independent pairing), Cycle, P25, P75, S5 and S4. SG uses the versioned v4 observer. The original noise and adaptation-off tasks remain. No new fresh predictor fits. Evaluation seed 100, 50 matched tasks and 48 source episodes remain fixed. Each of S6, C0 and C6 seeds 1 and 2 has two adaptive evaluations and one diagnostic, deduplicated by key with the original completion-driven provider. The original C0 monitor and checkpoint retention sidecar remain separate.

## Operations on the server

From this directory run the following read-only commands.

```bash
./monitor.sh --all
cat ~/adajepa-visual-robustness/priority17/handoff*.json
tail -n 20 ~/adajepa-visual-robustness/priority17/gpu{0,1,2}.log
tmux ls
```

Private state and timestamped preflight evidence are under ~/adajepa-visual-robustness/priority17 including backup, backup.sha, pins.json, policy.json, joint.json, verification.json and the handoff files. GPU 0 writes dispatch0.json after takeover. The three tmux sessions are pb17_gpu0, pb17_gpu1 and pb17_gpu2. SSH disconnects do not close these sessions.

Each handover waits for the original shared-evaluation lease, checks the immutable inputs, checks the exact original process identity and waits for a childless idle dispatcher. Only that dispatcher is retired using its PID file descriptor. No signal goes to a process group or a training process. GPU 0 takes both singleton locks and the hardware locks before dispatch. The versioned reviewer admission guard requires a common recorded PID and the four real locks instead of requiring all overnight work to finish first. Prior worker files and fit IDs remain intact.

Bootstrap scripts are one-time installation records. Do not replay prepare17.py or apply17.py against live manifests. start17.sh is the idempotent tmux entry point for absent sessions. On a crash inspect logs, manifests and occupied devices first. Joint jobs refuse to overwrite partial outputs, so recovery of interrupted joint training requires inspection. Native GPU 0 resumes from retained training state subject to existing checks. Failed or blocked entries remain visible. No automatic reboot service was installed.

The tests ran isolated CPU stand-ins through both native selection loops, verified lane order, stealing, repeated invocation, owner transition with temporary childless processes, and checked cross-queue ownership in a sandbox. The preflight also checked current locks and IDs, paired evaluation configuration, checkpoint inventory, conditional dependencies and resolved S6 training settings. No training was interrupted for a test.
