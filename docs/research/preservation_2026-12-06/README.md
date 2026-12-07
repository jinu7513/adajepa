# Paper B server preservation — December 6, 2026

The user expects SSH access to end in approximately four days and explicitly requested off-server preservation of model checkpoints, results and caches, plus a refreshed GitHub report. Raw training data is excluded by the user's subsequent choice.

**Status: initial snapshot and Release upload are in progress. Not all checkpoints are yet certified off-server.** [Release assets](https://github.com/jinu7513/adajepa/releases/tag/paper-b-preservation-2026-12-06) · [Restore instructions](RESTORE.md) · [Latest published backup ledger](status.json).

Initial local snapshot:13,362 file paths,368 checkpoint paths (265 unique checkpoint contents),49 packs totaling66.41GiB of unique payload; zero skipped files. [Checkpoint-to-pack index](checkpoint_inventory.csv). This is local capture coverage, not a claim that all49 packs are uploaded. A follow-up snapshot also preserves the small pinned DINOv2 torch.hub dependency.

## What is captured

All available checkpoint files and research outputs in the PushT and Medium runtime trees, including fixed epochs, stable copies of latest checkpoints, existing frozen predictors, evaluation logs/outcomes, derived feature caches, manifests, gates and invalidated records. The analysis workspace and Paper B source/docs are included, as are the original initialization checkpoint, experiment run outputs and small evaluation target banks. Runtime source snapshots preserve uncommitted research code outside the public worktree.

Objects are SHA256-deduplicated; aliases and original workspace-relative paths remain in each manifest. Immutable tar packs stay below the GitHub Release per-asset2GiB limit, using a1,500MiB target. No model weight is added to Git history. Raw187GiB training/render data, virtualenvs, Git object stores, W&B directories, SSH keys and credential files are excluded. This is research recovery, not a full operating-system backup.

## Current versus future outputs

A separate low-priority CPU/I/O watcher runs for96 hours. It snapshots new/changed artifacts every5 hours; mutable latest checkpoint versions are refreshed every12 hours and at the final pass. A separate uploader publishes closed packs while packaging continues and verifies remote asset size/SHA256. Existing training and experiment queues are never stopped or restarted by preservation.

The watcher preserves changes using explicit timestamped manifests. It cannot promise to capture a file written after the final pass or after SSH is revoked. The latest fully uploaded manifest is the recoverable boundary. Inspect local `status.json`, `upload_status.json`, `upload_verification.json` and `watcher.json` under `/home/jinwoo/adajepa-preservation-20261206` while access remains available.

GitHub asset digest verification is used when available; otherwise the uploader downloads the asset and verifies SHA256. A local archive, a created release or a partially uploaded asset is not completion. The initial release remains explicitly partial until every pack referenced by the snapshot manifest has passed remote verification.

## Validation and recovery

The backup/restore tests exercise duplicate-content restoration, incremental snapshots, secret-file exclusion, mismatch refusal and malformed archive/path handling. A real uploaded pack was downloaded again, its SHA256 matched, and an extracted epoch1 checkpoint loaded successfully on CPU. [Round-trip evidence](roundtrip_test.json). This tests one artifact, not all checkpoint semantics. Preserve the exact original source/epoch/cohort identities rather than loading an arbitrary latest checkpoint for a reported experiment.

[Restore procedure](RESTORE.md) · [Backup implementation](../../../scripts/preserve_research.py) · [Tests](../../../tests/test_preserve_research.py) · [Raw-data source archive hashes](raw_data_sources.json).

A refreshed scientific review is [here](../paper_b_review_2026-12-06/README.md). Backup transport status and scientific experiment completion are separate: pending fresh/Medium/oracle results do not become completed simply because their runner is archived.
