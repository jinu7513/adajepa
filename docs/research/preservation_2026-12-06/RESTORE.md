# Restore on a new server

## Obtain a complete version

Clone `research/paper-b-predictor-compatible`. Download the Release assets from tag `paper-b-preservation-2026-12-06`. A partially populated release is not a complete backup. Select a manifest only after all packs named by its catalog are present; verify its files through the restore command below.

```bash
git clone --branch research/paper-b-predictor-compatible https://github.com/jinu7513/adajepa.git
mkdir -p paper-b-assets
gh release download paper-b-preservation-2026-12-06 --repo jinu7513/adajepa --pattern '*.tar' --pattern 'manifest-*.json' --dir paper-b-assets
```

Choose the latest successfully uploaded `manifest-YYYYMMDDTHHMMSSZ.json` explicitly. Do not choose a manifest solely because a local filename is newest if required packs are absent.

```bash
python3 adajepa/scripts/preserve_research.py restore \
  --manifest paper-b-assets/manifest-CHOOSE-VERIFIED-SNAPSHOT.json \
  --packs paper-b-assets --out restored
```

The restore script validates each object's SHA256, rejects traversal paths, and refuses to overwrite a different existing file. Relative paths reconstruct the original `/home/jinwoo/` workspace roots under `restored/`. File symlink aliases are materialized from their preserved contents. Directory symlink/external runtime dependencies still require environment reconstruction; this is not a bootable machine image. Allow enough disk space for archives, deduplicated staging objects and restored files.

## Rebuild environments and datasets

Use [PushT package versions](pusht_packages.txt), [Medium package versions](medium_packages.txt), and each runtime's `environment.yaml`. Install a PyTorch/CUDA build suitable for the destination GPU. Do not blindly reuse the old virtualenv, host-specific `.pth` files or binary graphics sysroot. Medium requires MuJoCo210/mujoco-py and suitable OSMesa/OpenGL libraries; its runtime wrapper and preparation source are included in the source snapshot.

The small pinned DINOv2 torch.hub source/checkpoint dependency is included in a follow-up snapshot. On a new username/path, set `TORCH_HOME` to the restored `.cache/torch` directory before model loading, or install/download the matching dependency explicitly.

The user explicitly excluded the approximately187GiB raw training/render bank. Upstream runtime README records these sources:

- [Released PushT checkpoints and data](https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing): obtain `pusht_noise.zip` and the evaluation bank as appropriate.
- [Released Medium source data](https://drive.google.com/drive/folders/1qbPO9MK7LwX2GBQq-fP_xXoy82wYlkde?usp=sharing): obtain `point_maze_medium_states.zip` and regenerate paired rendered data using the archived `scripts/prepare_medium.py`.

[Local source archive identities](raw_data_sources.json) record SHA256 and size for matching downloads. Source links come from the existing runtime README; continued external availability is not guaranteed. The small evaluation targets, derived analysis caches and research outputs are included, but inclusion is determined by the manifest, not by this prose.

## Rebase paths without invalidating history

Historical protocols contain absolute paths and source hashes. Keep a pristine restored copy. In a separate working copy, use `scripts.portability.rebase_metadata` with an explicit old→new prefix mapping, review its dry run, then apply. Environment variables alone do not rewrite JSON/YAML paths. Record migrated protocol/source hashes as a new execution revision rather than disabling original hash checks.

Before executing any resumed job:

1. Inspect actual checkpoint epoch and optimizer metadata. `model_latest` is a timestamped recovery snapshot, not proof of completed training. Original gates and invalidation records remain authoritative evidence.
2. Rebuild/test CPU imports, task identities, normalization and simulator rendering. Check the actual Hydra entrypoint with `--cfg job`; configuration composition alone previously missed an import-path failure.
3. Reconstruct a queue from completion markers and validated artifacts. Do not run copied PID/status files as a live scheduler or restart every historical worker.
4. Re-establish GPU admission locks on the new server. The old processes continue on the old server until access ends; avoid duplicate execution while both are reachable.

The current snapshot is file-consistent, not a globally paused training image. Each record stores its capture time. Concurrently changing files are deferred; previous verified versions are retained. Latest checkpoint copies pass ZIP CRC validation before packaging, and all restored bytes pass SHA256 verification. That is transport/integrity verification, not a guarantee every training loop can resume at an arbitrary mid-epoch update.
