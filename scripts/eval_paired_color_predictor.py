"""Paired color intervention with identical physical frames and actions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from datasets.img_transforms import default_transform
from datasets.pusht_dset import FixedColorPushTDataset, PushTDataset
from plan import load_model


def mean_norm(tensor):
    return float(torch.linalg.vector_norm(tensor.float(), dim=-1).mean().item())


def mean_cosine(left, right):
    return float(torch.nn.functional.cosine_similarity(left.float(), right.float(), dim=-1).mean().item())


def mean_mse(left, right):
    return float(torch.mean((left.float() - right.float()) ** 2).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=128)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.model_dir / "hydra.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.model_dir / "checkpoints" / f"model_{args.epoch}.pth",
                       cfg, cfg.num_action_repeat, device).eval()
    common = dict(n_rollout=None, transform=default_transform(cfg.img_size),
                  data_path=str(args.data_root / "val"),
                  normalize_action=cfg.normalize_action, with_velocity=True)
    clean = PushTDataset(**common)
    red = FixedColorPushTDataset(color_domain="redBlock", **common)
    assert len(clean) == len(red)
    rows = []
    visual_dim = model.encoder.emb_dim
    for episode in range(min(args.episodes, len(clean))):
        if clean.get_seq_length(episode) < 20:
            continue
        indices = tuple(range(20))
        obs_c, act_c, state_c, _ = clean.get_frames(episode, indices)
        obs_r, act_r, state_r, _ = red.get_frames(episode, indices)
        if not torch.equal(act_c, act_r) or not torch.equal(state_c, state_r):
            raise ValueError(f"Unpaired physical trajectory at episode {episode}")
        obs_c = {k: v[::5].unsqueeze(0).to(device) for k, v in obs_c.items()}
        obs_r = {k: v[::5].unsqueeze(0).to(device) for k, v in obs_r.items()}
        actions = act_c.reshape(1, 4, 10).to(device)
        with torch.no_grad():
            z_c = model.encode(obs_c, actions)
            z_r = model.encode(obs_r, actions)
            pred_c = model.predict(z_c[:, :3])[..., :visual_dim]
            pred_r = model.predict(z_r[:, :3])[..., :visual_dim]
            target_c = z_c[:, 1:, :, :visual_dim]
            target_r = z_r[:, 1:, :, :visual_dim]
            input_shift = mean_norm(z_c[:, :3, :, :visual_dim] - z_r[:, :3, :, :visual_dim])
            output_shift = mean_norm(pred_c - pred_r)
            clean_error = mean_norm(pred_c - target_c)
            red_error = mean_norm(pred_r - target_r)
            clean_motion = mean_norm(z_c[:, 1:, :, :visual_dim] - z_c[:, :3, :, :visual_dim])
            target_shift = mean_norm(target_c - target_r)
            transition_c = pred_c - z_c[:, :3, :, :visual_dim]
            transition_r = pred_r - z_r[:, :3, :, :visual_dim]
            transition_shift = mean_norm(transition_c - transition_r)
            transition_norm = mean_norm(transition_c)
            residual_shift = mean_norm((pred_c - target_c) - (pred_r - target_r))
            embedding_cos = mean_cosine(z_c[:, :, :, :visual_dim], z_r[:, :, :, :visual_dim])
            embedding_mse = mean_mse(z_c[:, :, :, :visual_dim], z_r[:, :, :, :visual_dim])
            clean_pred_target_cos = mean_cosine(pred_c, target_c)
            clean_pred_target_mse = mean_mse(pred_c, target_c)
            red_pred_target_cos = mean_cosine(pred_r, target_r)
            red_pred_target_mse = mean_mse(pred_r, target_r)
            rows.append(dict(episode=episode, input_shift=input_shift,
                             output_shift=output_shift, target_shift=target_shift,
                             clean_error=clean_error, red_error=red_error,
                             clean_motion=clean_motion,
                             transition_shift=transition_shift,
                             transition_norm=transition_norm,
                             residual_shift=residual_shift,
                             embedding_cos=embedding_cos,
                             embedding_mse=embedding_mse,
                             clean_pred_target_cos=clean_pred_target_cos,
                             clean_pred_target_mse=clean_pred_target_mse,
                             red_pred_target_cos=red_pred_target_cos,
                             red_pred_target_mse=red_pred_target_mse))
    if not rows:
        raise ValueError("No sufficiently long paired episodes")
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "episode"}
    summary["n_episodes"] = len(rows)
    summary["output_to_input_shift"] = summary["output_shift"] / max(summary["input_shift"], 1e-12)
    summary["output_to_motion_shift"] = summary["output_shift"] / max(summary["clean_motion"], 1e-12)
    summary["transition_shift_to_transition_norm"] = summary["transition_shift"] / max(summary["transition_norm"], 1e-12)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "per_episode.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
