import os
import random
import time
import json
import hydra
import torch
import wandb
import logging
import warnings
import threading
import itertools
import numpy as np
from tqdm import tqdm
from omegaconf import OmegaConf, open_dict
from einops import rearrange
from accelerate import Accelerator
from torchvision import utils
import torch.distributed as dist
from pathlib import Path
from collections import OrderedDict
from hydra.types import RunMode
from hydra.core.hydra_config import HydraConfig
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from metrics.image_metrics import eval_images
from models.inverse_action import InverseActionHead
from models.observed_delta_inverse import ObservedDeltaInverse
from models.sigreg import sigreg
from scripts.two_track_sampling import audit_windows, appearance_counts
from utils import slice_trajdict_with_t, cfg_to_dict, seed, sample_tensors
import custom_resolvers  # noqa: F401  # Registers OmegaConf resolvers at import time.

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

class Trainer:
    @staticmethod
    def _last_epoch_exclusive(saved_epoch, epoch_budget, gradient_mode):
        if gradient_mode is not None:
            return epoch_budget + 1
        return saved_epoch + epoch_budget + 1

    def __init__(self, cfg):
        self.cfg = cfg
        self._validate_gradient_ablation(cfg)
        with open_dict(cfg):
            cfg["saved_folder"] = os.getcwd()
            log.info(f"Model saved dir: {cfg['saved_folder']}")
        cfg_dict = cfg_to_dict(cfg)
        model_name = cfg_dict["saved_folder"].split("checkpoints/")[-1]
        model_name += f"_f{self.cfg.frameskip}_h{self.cfg.num_hist}_p{self.cfg.num_pred}"

        if HydraConfig.get().mode == RunMode.MULTIRUN:
            log.info(" Multirun setup begin...")
            log.info(f"SLURM_JOB_NODELIST={os.environ['SLURM_JOB_NODELIST']}")
            log.info(f"DEBUGVAR={os.environ['DEBUGVAR']}")
            # ==== init ddp process group ====
            os.environ["RANK"] = os.environ["SLURM_PROCID"]
            os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
            os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
            try:
                dist.init_process_group(
                    backend="nccl",
                    init_method="env://",
                    timeout=timedelta(minutes=5),  # Set a 5-minute timeout
                )
                log.info("Multirun setup completed.")
            except Exception as e:
                log.error(f"DDP setup failed: {e}")
                raise
            torch.distributed.barrier()
            # # ==== /init ddp process group ====

        mixed_precision = self.cfg.training.get("mixed_precision", "no")
        self.accelerator = Accelerator(
            log_with="wandb",
            mixed_precision=mixed_precision,
        )
        log.info(f"Accelerate mixed precision: {mixed_precision}")
        log.info(
            f"rank: {self.accelerator.local_process_index}  model_name: {model_name}"
        )
        self.device = self.accelerator.device
        log.info(f"device: {self.device}   model_name: {model_name}")
        self.base_path = os.path.dirname(os.path.abspath(__file__))

        self.num_reconstruct_samples = self.cfg.training.num_reconstruct_samples
        self.total_epochs = self.cfg.training.epochs
        self.epoch = 0
        self._resume_batch = 0
        self.epoch_log = OrderedDict()
        self._resume_rng = None
        self.optimizer_steps = 0
        self.decoder_start_epoch = int(self.cfg.training.get("decoder_start_epoch", 1))
        if self.decoder_start_epoch < 1:
            log.warning(
                f"decoder_start_epoch={self.decoder_start_epoch} is invalid; clamping to 1"
            )
            self.decoder_start_epoch = 1
        log.info(f"Decoder training will start at epoch {self.decoder_start_epoch}")

        assert cfg.training.batch_size % self.accelerator.num_processes == 0, (
            "Batch size must be divisible by the number of processes. "
            f"Batch_size: {cfg.training.batch_size} num_processes: {self.accelerator.num_processes}."
        )

        OmegaConf.set_struct(cfg, False)
        cfg.effective_batch_size = cfg.training.batch_size
        cfg.gpu_batch_size = cfg.training.batch_size // self.accelerator.num_processes
        OmegaConf.set_struct(cfg, True)

        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            wandb_run_id = None
            if os.path.exists("hydra.yaml"):
                existing_cfg = OmegaConf.load("hydra.yaml")
                wandb_run_id = existing_cfg["wandb_run_id"]
                log.info(f"Resuming Wandb run {wandb_run_id}")

            wandb_dict = OmegaConf.to_container(cfg, resolve=True)
            if self.cfg.debug:
                log.info("WARNING: Running in debug mode...")
                self.wandb_run = wandb.init(
                    project=self.cfg.get("wandb_project", f"temporal_straightening_{self.cfg.env.name}"),
                    config=wandb_dict,
                    id=wandb_run_id,
                    resume="allow",
                )
            else:
                self.wandb_run = wandb.init(
                    project=self.cfg.get("wandb_project", f"temporal_straightening_{self.cfg.env.name}"),
                    config=wandb_dict,
                    id=wandb_run_id,
                    resume="allow",
                )
            OmegaConf.set_struct(cfg, False)
            cfg.wandb_run_id = self.wandb_run.id
            OmegaConf.set_struct(cfg, True)
            wandb.run.name = self.cfg.get("wandb_run_name", model_name)
            with open(os.path.join(os.getcwd(), "hydra.yaml"), "w") as f:
                f.write(OmegaConf.to_yaml(cfg, resolve=True))

        seed(cfg.training.seed)
        log.info(f"Loading dataset from {self.cfg.env.dataset.data_path} ...")
        self.datasets, traj_dsets = hydra.utils.call(
            self.cfg.env.dataset,
            num_hist=self.cfg.num_hist,
            num_pred=self.cfg.num_pred,
            frameskip=self.cfg.frameskip,
        )

        self.train_traj_dset = traj_dsets["train"]
        self.val_traj_dset = traj_dsets["valid"]
        if self.cfg.training.get("research_track", None) is not None and self.accelerator.is_main_process:
            audit_windows(self.datasets["train"], self.cfg.gpu_batch_size,
                          self.cfg.training.epochs, os.getcwd())

        self.dataloaders = {
            x: torch.utils.data.DataLoader(
                self.datasets[x],
                batch_size=self.cfg.gpu_batch_size,
                shuffle=False, # already shuffled in TrajSlicerDataset
                num_workers=self.cfg.env.num_workers,
                collate_fn=None,
                pin_memory=True,
                persistent_workers=True,
                generator=(torch.Generator().manual_seed(int(cfg.training.seed) + int(x == "valid"))
                           if cfg.training.get("research_track") == "factorial16" else None),
            )
            for x in ["train", "valid"]
        }

        log.info(f"dataloader batch size: {self.cfg.gpu_batch_size}")

        self.dataloaders["train"], self.dataloaders["valid"] = self.accelerator.prepare(
            self.dataloaders["train"], self.dataloaders["valid"]
        )

        self.encoder = None
        self.action_encoder = None
        self.proprio_encoder = None
        self.predictor = None
        self.decoder = None
        self.inverse_head = None
        self.factorial_inverse_head = None
        self.train_encoder = self.cfg.model.train_encoder
        self.train_predictor = self.cfg.model.train_predictor
        self.train_decoder = self.cfg.model.train_decoder
        log.info(f"Train encoder, predictor, decoder:\
            {self.cfg.model.train_encoder}\
            {self.cfg.model.train_predictor}\
            {self.cfg.model.train_decoder}")

        self._keys_to_save = [
            "epoch",
        ]
        self._keys_to_save += (
            ["encoder", "encoder_optimizer"] if self.train_encoder else
            (["encoder"] if self.cfg.training.get("save_frozen_encoder", False) else [])
        )
        self._keys_to_save += (
            ["predictor", "predictor_optimizer", "action_encoder_optimizer"]
            if self.train_predictor and self.cfg.has_predictor
            else []
        )
        self._keys_to_save += (
            ["decoder", "decoder_optimizer"] if self.train_decoder else []
        )
        self._keys_to_save += ["action_encoder", "proprio_encoder"]
        if self.cfg.training.get("inverse_weight", 0) > 0:
            self._keys_to_save += ["inverse_head", "inverse_optimizer"]
        if self.cfg.training.get("research_track") == "factorial16" and self.cfg.training.get("factorial_inverse_weight", 0) > 0:
            self._keys_to_save += ["factorial_inverse_head", "factorial_inverse_optimizer"]
        if self.cfg.training.get("research_track") == "factorial16":
            self._keys_to_save += ["optimizer_steps"]

        self.init_models()
        self.init_optimizers()

        if self._resume_rng is not None:
            rng = self._resume_rng
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(rng["cuda"])

    @staticmethod
    def _validate_gradient_ablation(cfg):
        track = cfg.training.get("research_track", None)
        inverse_weight = float(cfg.training.get("inverse_weight", 0))
        if track == "factorial16":
            if inverse_weight != 0 or cfg.env.dataset.get("color_pair_mode") not in ("default_only", "same_window_random", "cross_window_random"):
                raise ValueError("Factorial requires default_only, same_window_random or cross_window_random and legacy inverse off")
            if cfg.env.dataset.get("validation_color_domain") is not None:
                raise ValueError("Factorial selection validation must use training colors")
            if tuple(cfg.env.dataset.color_domains) != ("default", "blue", "green"):
                raise ValueError("Factorial training colors must be default, blue, green")
            if cfg.model.get("forward_mode", "direct") not in ("direct", "residual"):
                raise ValueError("Invalid factorial forward mode")
        elif track == "cross_color_jepa":
            if inverse_weight != 0 or cfg.env.dataset.get("color_pair_mode", None) is None:
                raise ValueError("Cross-color track requires paired renders and JEPA loss only")
        elif track == "mi_jepa":
            if cfg.env.dataset.get("color_pair_mode", None) is not None or cfg.env.dataset.get("color_domains", None) is not None:
                raise ValueError("MI track must not use cross-color training")
            if inverse_weight < 0:
                raise ValueError("inverse_weight must be nonnegative")
        elif track is not None:
            raise ValueError("Unknown research track: {}".format(track))
        mode = cfg.training.get("gradient_mode", None)
        if mode is None:
            return
        if mode not in ("predictor_only", "joint"):
            raise ValueError("training.gradient_mode must be predictor_only or joint")
        if cfg.model.train_encoder != (mode == "joint"):
            raise ValueError("training.gradient_mode disagrees with model.train_encoder")
        if not cfg.training.get("encoder_eval_mode", False):
            raise ValueError("Gradient ablation requires encoder_eval_mode=true in both modes")
        if not cfg.model.train_predictor or not cfg.has_predictor:
            raise ValueError("Gradient ablation requires a trainable predictor")
        if not cfg.training.stop_grad:
            raise ValueError("Gradient ablation requires stop_grad=true on future targets")
        if cfg.has_decoder or cfg.model.train_decoder:
            raise ValueError("Gradient ablation uses predictive loss without a decoder")
        if cfg.training.vcreg or cfg.training.straighten:
            raise ValueError("Gradient ablation does not add regularization losses")
        if cfg.num_pred != 1:
            raise ValueError("Current AdaJEPA training supports num_pred=1 only")

    def _configure_encoder_trainability(self):
        base_model = getattr(self.encoder, "base_model", None)
        if base_model is not None:
            for param in base_model.parameters():
                param.requires_grad = False
            log.info("Encoder base_model is frozen.")

        if not self.train_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
            log.info("Encoder is fully frozen (train_encoder=False).")
            return

        # train_encoder=True: keep non-backbone encoder modules trainable.
        for name, param in self.encoder.named_parameters():
            if not name.startswith("base_model."):
                param.requires_grad = True
        log.info("Encoder base_model frozen; non-backbone encoder modules are trainable.")

    def _log_trainable_params(self, module, module_name):
        if not self.accelerator.is_main_process:
            return
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        log.info(f"[{module_name}] trainable params: {trainable} / {total}")
        for name, param in module.named_parameters():
            if param.requires_grad:
                log.info(f"[{module_name}] trainable: {name} shape={tuple(param.shape)}")

    def decoder_training_active(self):
        return (
            self.cfg.has_decoder
            and self.train_decoder
            and self.epoch >= self.decoder_start_epoch
        )

    def save_ckpt(self, partial_batch=None):
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            if not os.path.exists("checkpoints"):
                os.makedirs("checkpoints")
            ckpt = {}
            for k in self._keys_to_save:
                v = self.__dict__.get(k, None)
                if k.endswith("_optimizer") and v is not None:
                    ckpt[k] = v.state_dict()
                elif hasattr(v, "module"):
                    ckpt[k] = self.accelerator.unwrap_model(v)
                else:
                    ckpt[k] = v
            if self.cfg.training.get("research_track", None) is not None:
                ckpt["partial_batch"] = partial_batch
                if partial_batch is not None:
                    ckpt["partial_epoch_log"] = self.epoch_log
                ckpt["rng_state"] = {
                    "python": random.getstate(),
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                }
            latest_path = Path("checkpoints/model_latest.pth")
            epoch_path = Path(f"checkpoints/model_{self.epoch}.pth")
            latest_tmp = latest_path.with_suffix(".pth.tmp")
            epoch_tmp = epoch_path.with_suffix(".pth.tmp")
            torch.save(ckpt, latest_tmp)
            selected_epochs = self.cfg.training.get("checkpoint_epochs", None)
            # Keep the geometry trajectory without changing evaluation epoch selection.
            archive_every_epoch = self.cfg.training.get(
                "archive_every_epoch", self.cfg.training.get("research_track", None) is not None
            )
            if partial_batch is None and (
                archive_every_epoch or selected_epochs is None or self.epoch in selected_epochs
            ):
                if epoch_tmp.exists():
                    epoch_tmp.unlink()
                os.link(latest_tmp, epoch_tmp)
                os.replace(epoch_tmp, epoch_path)
            os.replace(latest_tmp, latest_path)
            log.info("Saved model to {}".format(os.getcwd()))
            ckpt_path = os.path.join(os.getcwd(), f"checkpoints/model_{self.epoch}.pth")
        else:
            ckpt_path = None
        model_name = self.cfg["saved_folder"].split("/")[-1]
        model_epoch = self.epoch
        return ckpt_path, model_name, model_epoch

    def load_ckpt(self, filename="model_latest.pth"):
        ckpt = torch.load(filename, map_location="cpu", weights_only=False)
        self._loaded_optim_state = {}
        for k, v in ckpt.items():
            if k.endswith("_optimizer") and isinstance(v, dict):
                self._loaded_optim_state[k] = v
            elif k == "rng_state":
                self._resume_rng = v
            elif k == "partial_batch":
                self._resume_batch = int(v) if v is not None else 0
            elif k == "partial_epoch_log":
                self.epoch_log = v
            else:
                self.__dict__[k] = v
        not_in_ckpt = set(self._keys_to_save) - set(ckpt.keys())
        if len(not_in_ckpt):
            log.warning("Keys not found in ckpt: %s", not_in_ckpt)

    def init_models(self):
        model_ckpt = Path(self.cfg.saved_folder) / "checkpoints" / "model_latest.pth"
        source_predictor = None
        if model_ckpt.exists():
            self.load_ckpt(model_ckpt)
            log.info(f"Resuming from epoch {self.epoch}: {model_ckpt}")
        elif self.cfg.training.get("initial_checkpoint", None):
            source_path = Path(self.cfg.training.initial_checkpoint)
            if not source_path.is_file():
                raise FileNotFoundError(f"Initial AdaJEPA checkpoint missing: {source_path}")
            source = torch.load(source_path, map_location="cpu", weights_only=False)
            required = {"encoder", "predictor", "action_encoder", "proprio_encoder"}
            if required - source.keys():
                raise ValueError(f"Initial checkpoint lacks {sorted(required - source.keys())}")
            if self.cfg.training.get("gradient_mode", None) is not None:
                absent = [key for key in required if source[key] is None]
                if absent:
                    raise ValueError(f"Gradient ablation needs initialized checkpoint modules: {absent}")
            self.encoder = source["encoder"]
            self.action_encoder = source["action_encoder"]
            self.proprio_encoder = source["proprio_encoder"]
            source_predictor = source["predictor"]
            log.info("Initialized AdaJEPA components from %s", source_path)

        # initialize encoder
        if self.encoder is None:
            encoder_kwargs = {}
            if (
                hasattr(self.cfg.encoder, "projector_config")
                and self.cfg.encoder.projector_config is not None
            ):
                encoder_kwargs["projector_config"] = hydra.utils.instantiate(
                    self.cfg.encoder.projector_config
                )
            self.encoder = hydra.utils.instantiate(
                self.cfg.encoder,
                **encoder_kwargs,
            )
        self._configure_encoder_trainability()

        if self.proprio_encoder is None:
            self.proprio_encoder = hydra.utils.instantiate(
                self.cfg.proprio_encoder,
                in_chans=self.datasets["train"].proprio_dim,
                emb_dim=self.cfg.proprio_emb_dim,
            )
        proprio_emb_dim = self.proprio_encoder.emb_dim
        print(f"Proprio encoder type: {type(self.proprio_encoder)}")
        self.proprio_encoder = self.accelerator.prepare(self.proprio_encoder)

        if self.action_encoder is None:
            self.action_encoder = hydra.utils.instantiate(
                self.cfg.action_encoder,
                in_chans=self.datasets["train"].action_dim,
                emb_dim=self.cfg.action_emb_dim,
            )
        action_emb_dim = self.action_encoder.emb_dim
        print(f"Action encoder type: {type(self.action_encoder)}")

        self.action_encoder = self.accelerator.prepare(self.action_encoder)

        if self.accelerator.is_main_process:
            self.wandb_run.watch(self.action_encoder)
            self.wandb_run.watch(self.proprio_encoder)

        # initialize predictor
        if self.encoder.latent_ndim == 1:  # if feature is 1D
            num_patches = 1
        else:
            decoder_scale = 16  # from vqvae
            num_side_patches = self.cfg.img_size // decoder_scale
            num_patches = num_side_patches**2

        if self.cfg.concat_dim == 0:
            num_patches += 2

        if self.cfg.has_predictor:
            if self.predictor is None:
                is_film = str(self.cfg.predictor._target_).endswith("TransitionFiLMPredictor")
                if source_predictor is not None and not is_film:
                    self.predictor = source_predictor
                else:
                    predictor_kwargs = {}
                    if is_film:
                        predictor_kwargs["visual_dim"] = self.encoder.emb_dim
                        predictor_kwargs["action_dim"] = action_emb_dim * self.cfg.num_action_repeat
                    self.predictor = hydra.utils.instantiate(
                        self.cfg.predictor,
                        num_patches=num_patches,
                        num_frames=self.cfg.num_hist,
                        dim=self.encoder.emb_dim
                        + (
                            proprio_emb_dim * self.cfg.num_proprio_repeat
                            + action_emb_dim * self.cfg.num_action_repeat
                        ) * self.cfg.concat_dim,
                        **predictor_kwargs,
                    )
                    if source_predictor is not None:
                        missing, unexpected = self.predictor.load_state_dict(
                            source_predictor.state_dict(), strict=False
                        )
                        if unexpected or any(not key.startswith(("context_net.", "film.")) for key in missing):
                            raise ValueError(f"Predictor initialization mismatch: missing={missing}, unexpected={unexpected}")
            if not self.train_predictor:
                for param in self.predictor.parameters():
                    param.requires_grad = False

        # initialize decoder
        if self.cfg.has_decoder:
            if self.decoder is None:
                if self.cfg.env.decoder_path is not None:
                    decoder_path = os.path.join(
                        self.base_path, self.cfg.env.decoder_path
                    )
                    ckpt = torch.load(decoder_path)
                    if isinstance(ckpt, dict):
                        self.decoder = ckpt["decoder"]
                    else:
                        self.decoder = torch.load(decoder_path)
                    log.info(f"Loaded decoder from {decoder_path}")
                else:
                    decoder_kwargs = {
                        "emb_dim": self.encoder.emb_dim,  
                    }
                    if (
                        hasattr(self.cfg.encoder, "projector_config")
                        and self.cfg.encoder.projector_config is not None
                        and "conv_layers" in self.cfg.encoder.projector_config
                    ):
                        decoder_kwargs["projector_cfg"] = self.cfg.encoder.projector_config
                        log.info(f"Passing projector_cfg to decoder")
                    decoder_kwargs["_recursive_"] = False
                    self.decoder = hydra.utils.instantiate(self.cfg.decoder, **decoder_kwargs)
            if not self.train_decoder:
                for param in self.decoder.parameters():
                    param.requires_grad = False
        self.encoder, self.predictor, self.decoder = self.accelerator.prepare(
            self.encoder, self.predictor, self.decoder
        )
        self.model = hydra.utils.instantiate(
            self.cfg.model,
            encoder=self.encoder,
            proprio_encoder=self.proprio_encoder,
            action_encoder=self.action_encoder,
            predictor=self.predictor,
            decoder=self.decoder,
            proprio_dim=proprio_emb_dim,
            action_dim=action_emb_dim,
            concat_dim=self.cfg.concat_dim,
            num_action_repeat=self.cfg.num_action_repeat,
            num_proprio_repeat=self.cfg.num_proprio_repeat,
            straighten=self.cfg.training.get("straighten", False),
            stop_grad=self.cfg.training.get("stop_grad", True),
            encoder_eval_mode=self.cfg.training.get("encoder_eval_mode", False),
            vcreg=self.cfg.training.get("vcreg", False),
            vcreg_std_coeff=self.cfg.training.get("vcreg_std_coeff", 0),
            vcreg_cov_coeff=self.cfg.training.get("vcreg_cov_coeff", 0),
            vcreg_apply_to=self.cfg.training.get("vcreg_apply_to", "enc"),
            forward_mode=self.cfg.model.get("forward_mode", "direct"),
        )
        self._log_trainable_params(self.model, "model")
        if self.cfg.training.get("inverse_weight", 0) > 0:
            if self.inverse_head is None:
                self.inverse_head = InverseActionHead(
                    visual_dim=self.encoder.emb_dim,
                    action_dim=self.datasets["train"].action_dim,
                    horizons=self.cfg.training.get("inverse_horizons", (1, 2, 3)),
                )
            self.inverse_head = self.accelerator.prepare(self.inverse_head)
            self._log_trainable_params(self.inverse_head, "inverse_head")
        if self.cfg.training.get("research_track") == "factorial16" and self.cfg.training.get("factorial_inverse_weight", 0) > 0:
            if self.factorial_inverse_head is None:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(int(self.cfg.training.seed))
                    self.factorial_inverse_head = ObservedDeltaInverse(
                        visual_dim=self.encoder.emb_dim,
                        action_dim=self.datasets["train"].action_dim,
                        hidden_dim=int(self.cfg.training.get("factorial_inverse_hidden", 128)),
                    )
            self.factorial_inverse_head = self.accelerator.prepare(self.factorial_inverse_head)

    def init_optimizers(self):
        if self.factorial_inverse_head is not None:
            self.factorial_inverse_optimizer = self.accelerator.prepare(torch.optim.AdamW(
                self.factorial_inverse_head.parameters(),
                lr=float(self.cfg.training.get("factorial_inverse_lr", 5e-4)),
            ))
            if getattr(self, "_loaded_optim_state", None) and "factorial_inverse_optimizer" in self._loaded_optim_state:
                self.factorial_inverse_optimizer.load_state_dict(self._loaded_optim_state["factorial_inverse_optimizer"])
        if self.inverse_head is not None:
            self.inverse_optimizer = torch.optim.AdamW(
                self.inverse_head.parameters(), lr=self.cfg.training.get("inverse_lr", 5e-4)
            )
            self.inverse_optimizer = self.accelerator.prepare(self.inverse_optimizer)
            if getattr(self, "_loaded_optim_state", None) and "inverse_optimizer" in self._loaded_optim_state:
                self.inverse_optimizer.load_state_dict(self._loaded_optim_state["inverse_optimizer"])
        if self.cfg.training.get("gradient_mode", None) is not None and not self.train_encoder:
            self.encoder_optimizer = None
        else:
            self.encoder_optimizer = torch.optim.Adam(
                self.encoder.parameters(),
                lr=self.cfg.training.encoder_lr,
            )
            self.encoder_optimizer = self.accelerator.prepare(self.encoder_optimizer)
            if getattr(self, "_loaded_optim_state", None) and "encoder_optimizer" in self._loaded_optim_state:
                try:
                    self.encoder_optimizer.load_state_dict(self._loaded_optim_state["encoder_optimizer"])
                    log.info(f"Loaded encoder optimizer state from checkpoint.")
                except Exception as e:
                    log.warning(f"Failed to load encoder optimizer state: {e}")
        if self.cfg.has_predictor:
            self.predictor_optimizer = torch.optim.AdamW(
                self.predictor.parameters(),
                lr=self.cfg.training.predictor_lr,
            )
            self.predictor_optimizer = self.accelerator.prepare(
                self.predictor_optimizer
            )
            if getattr(self, "_loaded_optim_state", None) and "predictor_optimizer" in self._loaded_optim_state:
                try:
                    self.predictor_optimizer.load_state_dict(self._loaded_optim_state["predictor_optimizer"])
                    log.info(f"Loaded predictor optimizer state from checkpoint.")
                except Exception as e:
                    log.warning(f"Failed to load predictor optimizer state: {e}")

            self.action_encoder_optimizer = torch.optim.AdamW(
                itertools.chain(
                    self.action_encoder.parameters(), self.proprio_encoder.parameters()
                ),
                lr=self.cfg.training.action_encoder_lr,
            )
            self.action_encoder_optimizer = self.accelerator.prepare(
                self.action_encoder_optimizer
            )
            if getattr(self, "_loaded_optim_state", None) and "action_encoder_optimizer" in self._loaded_optim_state:
                try:
                    self.action_encoder_optimizer.load_state_dict(self._loaded_optim_state["action_encoder_optimizer"])
                    log.info(f"Loaded action/proprio optimizer state from checkpoint.")
                except Exception as e:
                    log.warning(f"Failed to load action/proprio optimizer state: {e}")

        if self.cfg.has_decoder:
            self.decoder_optimizer = torch.optim.Adam(
                self.decoder.parameters(), lr=self.cfg.training.decoder_lr
            )
            self.decoder_optimizer = self.accelerator.prepare(self.decoder_optimizer)
            if getattr(self, "_loaded_optim_state", None) and "decoder_optimizer" in self._loaded_optim_state:
                try:
                    self.decoder_optimizer.load_state_dict(self._loaded_optim_state["decoder_optimizer"])
                    log.info(f"Loaded decoder optimizer state from checkpoint.")
                except Exception as e:
                    log.warning(f"Failed to load decoder optimizer state: {e}")

        if self.cfg.training.get("gradient_mode", None) is not None and self.accelerator.is_main_process:
            groups = {}
            for name in ("encoder_optimizer", "predictor_optimizer", "action_encoder_optimizer"):
                optimizer = getattr(self, name, None)
                groups[name] = None if optimizer is None else [
                    {"lr": float(group["lr"]),
                     "parameters": sum(p.numel() for p in group["params"]),
                     "trainable_parameters": sum(p.numel() for p in group["params"] if p.requires_grad)}
                    for group in optimizer.param_groups
                ]
            if self.inverse_head is not None:
                groups["inverse_optimizer"] = [
                    {"lr": float(group["lr"]),
                     "parameters": sum(p.numel() for p in group["params"])}
                    for group in self.inverse_optimizer.param_groups
                ]
            protocol = {
                "mode": str(self.cfg.training.gradient_mode),
                "seed": int(self.cfg.training.seed),
                "num_hist": int(self.cfg.num_hist),
                "num_pred": int(self.cfg.num_pred),
                "frameskip": int(self.cfg.frameskip),
                "train_windows": len(self.datasets["train"]),
                "validation_windows": len(self.datasets["valid"]),
                "train_batches_per_epoch": len(self.dataloaders["train"]),
                "epochs": int(self.cfg.training.epochs),
                "optimizer_groups": groups,
            }
            with open("optimizer_groups.json", "w", encoding="utf-8") as stream:
                json.dump(protocol, stream, indent=2)
            log.info("Gradient-ablation optimizer groups: %s", groups)

    def monitor_jobs(self, lock):
        """
        check planning eval jobs' status and update logs
        """
        while True:
            with lock:
                finished_jobs = [
                    job_tuple for job_tuple in self.job_set if job_tuple[2].done()
                ]
                for epoch, job_name, job in finished_jobs:
                    result = job.result()
                    print(f"Logging result for {job_name} at epoch {epoch}: {result}")
                    log_data = {
                        f"{job_name}/{key}": value for key, value in result.items()
                    }
                    log_data["epoch"] = epoch
                    self.wandb_run.log(log_data)
                    self.job_set.remove((epoch, job_name, job))
            time.sleep(1)

    def run(self):
        if self.accelerator.is_main_process:
            executor = ThreadPoolExecutor(max_workers=4)
            self.job_set = set()
            lock = threading.Lock()

            self.monitor_thread = threading.Thread(
                target=self.monitor_jobs, args=(lock,), daemon=True
            )
            self.monitor_thread.start()

        init_epoch = self.epoch if self._resume_batch else self.epoch + 1
        # Gradient ablation treats epochs as a total budget, so a preempted
        # three-epoch run resumed from epoch 2 executes only epoch 3.
        final_epoch = self._last_epoch_exclusive(
            self.epoch, self.total_epochs, self.cfg.training.get("gradient_mode", None)
        )
        for epoch in range(init_epoch, final_epoch):
            self.epoch = epoch
            epoch_started = time.perf_counter()
            if self.cfg.training.get("research_track", None) is not None and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            if hasattr(self.train_traj_dset, "set_epoch"):
                self.train_traj_dset.set_epoch(epoch)
                if self.accelerator.is_main_process:
                    pair_audit = appearance_counts(self.datasets["train"], epoch)
                    with open("appearance_pairs_epoch_{}.json".format(epoch), "w") as stream:
                        json.dump(pair_audit, stream, indent=2)
            if self.accelerator.is_main_process:
                decoder_active = self.decoder_training_active()
                log.info(
                    "Epoch %s decoder_active=%s (train_decoder=%s, decoder_start_epoch=%s)",
                    self.epoch,
                    decoder_active,
                    self.train_decoder,
                    self.decoder_start_epoch,
                )
            self.accelerator.wait_for_everyone()
            self.train()
            self.accelerator.wait_for_everyone()
            self.val()
            if self.cfg.training.get("research_track", None) is not None:
                self.logs_update({"epoch_wall_seconds": [time.perf_counter() - epoch_started]})
                if torch.cuda.is_available():
                    self.logs_update({"peak_gpu_memory_mib":
                                      [torch.cuda.max_memory_allocated() / (1024 * 1024)]})
            self.logs_flash(step=self.epoch)
            if self.epoch % self.cfg.training.save_every_x_epoch == 0:
                ckpt_path, model_name, model_epoch = self.save_ckpt()
                # main thread only: launch planning jobs on the saved ckpt
                if (
                    self.cfg.plan_settings.plan_cfg_path is not None
                    and ckpt_path is not None
                ):  # ckpt_path is only not None for main process
                    from plan import build_plan_cfg_dicts, launch_plan_jobs

                    cfg_dicts = build_plan_cfg_dicts(
                        plan_cfg_path=os.path.join(
                            self.base_path, self.cfg.plan_settings.plan_cfg_path
                        ),
                        ckpt_base_path=self.cfg.ckpt_base_path,
                        model_name=model_name,
                        model_epoch=model_epoch,
                        planner=self.cfg.plan_settings.planner,
                        goal_source=self.cfg.plan_settings.goal_source,
                        goal_H=self.cfg.plan_settings.goal_H,
                        alpha=self.cfg.plan_settings.alpha,
                    )
                    jobs = launch_plan_jobs(
                        epoch=self.epoch,
                        cfg_dicts=cfg_dicts,
                        plan_output_dir=os.path.join(
                            os.getcwd(), "submitit-evals", f"epoch_{self.epoch}"
                        ),
                    )
                    with lock:
                        self.job_set.update(jobs)

    def err_eval_single(self, z_pred, z_tgt):
        logs = {}
        for k in z_pred.keys():
            loss = self.model.emb_criterion(z_pred[k], z_tgt[k])
            logs[k] = loss
        return logs

    def err_eval(self, z_out, z_tgt, state_tgt=None):
        """
        z_pred: (b, n_hist, n_patches, emb_dim), doesn't include action dims
        z_tgt: (b, n_hist, n_patches, emb_dim), doesn't include action dims
        state:  (b, n_hist, dim)
        """
        logs = {}
        slices = {
            "full": (None, None),
            "pred": (-self.model.num_pred, None),
            "next1": (-self.model.num_pred, -self.model.num_pred + 1),
        }
        for name, (start_idx, end_idx) in slices.items():
            z_out_slice = slice_trajdict_with_t(
                z_out, start_idx=start_idx, end_idx=end_idx
            )
            z_tgt_slice = slice_trajdict_with_t(
                z_tgt, start_idx=start_idx, end_idx=end_idx
            )
            z_err = self.err_eval_single(z_out_slice, z_tgt_slice)

            logs.update({f"z_{k}_err_{name}": v for k, v in z_err.items()})

        return logs

    def train(self):
        if self.factorial_inverse_head is not None:
            self.factorial_inverse_head.train()
        if self.inverse_head is not None:
            self.inverse_head.train()
        train_loader = self.dataloaders["train"]
        total_batches = len(train_loader)
        start_batch = self._resume_batch
        if start_batch:
            # Skip indices in the batch sampler, not decoded video batches.
            train_loader = self.accelerator.skip_first_batches(
                train_loader, num_batches=start_batch
            )
        for i, data in enumerate(
            tqdm(train_loader, desc=f"Epoch {self.epoch} Train",
                 initial=start_batch, total=total_batches), start=start_batch
        ):
            if (self.cfg.training.get("research_track", None) is not None and
                    self.accelerator.is_main_process and i % 100 == 0):
                with open("sampling_progress.jsonl", "a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"epoch": self.epoch, "batch": i,
                                             "job_id": os.environ.get("SLURM_JOB_ID"),
                                             "examples_seen_approx": min(i * self.cfg.gpu_batch_size,
                                                                         len(self.datasets["train"]))}) + "\n")
            obs, act, state = data
            plot = i == 0  # only plot from the first batch
            decoder_active = self.decoder_training_active()
            self.model.train_decoder = decoder_active
            self.model.train()
            if self.cfg.has_decoder:
                self.decoder.train(decoder_active)
            z_out, visual_out, visual_reconstructed, loss, loss_components = self.model(
                obs, act
            )
            if self.inverse_head is not None:
                real_visual = self.model.encode_obs(obs)["visual"]
                inverse_loss, horizon_losses = self.inverse_head(real_visual, act)
                loss = loss + float(self.cfg.training.inverse_weight) * inverse_loss
                loss_components["inverse_loss"] = inverse_loss
                loss_components["inverse_weighted_loss"] = float(self.cfg.training.inverse_weight) * inverse_loss
                for horizon, value in horizon_losses.items():
                    loss_components["inverse_h{}".format(horizon)] = value
                if i % 100 == 0:
                    encoder_params = tuple(p for p in self.encoder.parameters() if p.requires_grad)
                    for name, branch_loss in (("jepa", loss_components["z_loss"]),
                                              ("inverse", float(self.cfg.training.inverse_weight) * inverse_loss)):
                        branch_grads = torch.autograd.grad(branch_loss, encoder_params,
                                                           retain_graph=True, allow_unused=True)
                        norms = [g.detach().float().norm() for g in branch_grads if g is not None]
                        loss_components["{}_encoder_grad_norm".format(name)] = (
                            torch.stack(norms).norm() if norms else loss.new_zeros(())
                        )
            if self.factorial_inverse_head is not None or self.cfg.training.get("factorial_sigreg_weight", 0) > 0:
                # This second encoding is of the actual source-color observed pair.
                # No predictor output or target-color observation enters either branch.
                observed_visual = self.model.encode_obs({"visual": obs["visual"], "proprio": obs["proprio"]})["visual"]
                if self.factorial_inverse_head is not None:
                    inverse_loss = self.factorial_inverse_head(observed_visual, act)
                    loss = loss + float(self.cfg.training.factorial_inverse_weight) * inverse_loss
                    loss_components["factorial_inverse_loss"] = inverse_loss
                if self.cfg.training.get("factorial_sigreg_weight", 0) > 0:
                    # Keep one independent source physical state per projection sample.
                    states = state[:, 0].detach().float()
                    unique, inverse_indices = torch.unique(states, dim=0, return_inverse=True)
                    gaussian_loss = observed_visual.new_zeros(())
                    if len(unique) >= 4:
                        order = torch.arange(len(states), device=states.device)
                        chosen = order.new_full((len(unique),), len(states))
                        chosen.scatter_reduce_(0, inverse_indices, order, reduce="amin")
                        generator = torch.Generator(device=observed_visual.device)
                        generator.manual_seed(int(self.cfg.training.seed) + self.optimizer_steps)
                        gaussian_loss = sigreg(
                            observed_visual.index_select(0, chosen),
                            projections=int(self.cfg.training.get("factorial_sigreg_projections", 128)),
                            generator=generator,
                        )
                    loss_components["factorial_sigreg_skipped"] = loss.new_tensor(float(len(unique) < 4))
                    loss = loss + float(self.cfg.training.factorial_sigreg_weight) * gaussian_loss
                    loss_components["factorial_sigreg_loss"] = gaussian_loss
                if i % 100 == 0:
                    encoder_params = tuple(p for p in self.encoder.parameters() if p.requires_grad)
                    branches = [("forward", loss_components["z_loss"])]
                    if self.factorial_inverse_head is not None:
                        branches.append(("inverse", float(self.cfg.training.factorial_inverse_weight) * inverse_loss))
                    if self.cfg.training.get("factorial_sigreg_weight", 0) > 0 and gaussian_loss.requires_grad:
                        branches.append(("sigreg", float(self.cfg.training.factorial_sigreg_weight) * gaussian_loss))
                    for name, branch in branches:
                        gradients = torch.autograd.grad(branch, encoder_params, retain_graph=True, allow_unused=True)
                        norms = [g.detach().float().norm() for g in gradients if g is not None]
                        loss_components[f"factorial_{name}_encoder_grad_norm"] = (
                            torch.stack(norms).norm() if norms else loss.new_zeros(())
                        )
            loss_components["loss"] = loss
            if self.cfg.training.get("research_track") == "factorial16" and not torch.isfinite(loss).item():
                raise FloatingPointError(f"Nonfinite factorial loss at epoch {self.epoch}, batch {i}")

            if self.encoder_optimizer is not None:
                self.encoder_optimizer.zero_grad()
            if self.inverse_head is not None:
                self.inverse_optimizer.zero_grad()
            if self.factorial_inverse_head is not None:
                self.factorial_inverse_optimizer.zero_grad()
            if decoder_active:
                self.decoder_optimizer.zero_grad()
            if self.cfg.has_predictor:
                self.predictor_optimizer.zero_grad()
                self.action_encoder_optimizer.zero_grad()

            self.accelerator.backward(loss)

            if self.cfg.training.get("gradient_mode", None) is not None:
                def gradient_norm(module):
                    grads = [p.grad.detach().float().norm() for p in module.parameters()
                             if p.grad is not None]
                    return torch.stack(grads).norm() if grads else loss.new_zeros(())
                loss_components["grad_encoder_norm"] = gradient_norm(self.encoder)
                loss_components["grad_predictor_norm"] = gradient_norm(self.predictor)

            if self.model.train_encoder:
                self.encoder_optimizer.step()
            if self.inverse_head is not None:
                self.inverse_optimizer.step()
            if self.factorial_inverse_head is not None:
                self.factorial_inverse_optimizer.step()
            if decoder_active:
                self.decoder_optimizer.step()
            if self.cfg.has_predictor and self.model.train_predictor:
                self.predictor_optimizer.step()
                self.action_encoder_optimizer.step()
            if self.cfg.training.get("research_track") == "factorial16":
                self.optimizer_steps += 1

            loss = self.accelerator.gather_for_metrics(loss).mean()

            loss_components = self.accelerator.gather_for_metrics(loss_components)
            loss_components = {
                key: value.mean().item() for key, value in loss_components.items()
            }
            if decoder_active and plot:
                # only eval images when plotting due to speed
                if self.cfg.has_predictor:
                    z_obs_out, z_act_out = self.model.separate_emb(z_out)
                    z_gt = self.model.encode_obs(obs)
                    z_tgt = slice_trajdict_with_t(z_gt, start_idx=self.model.num_pred)

                    state_tgt = state[:, -self.model.num_hist :]  # (b, num_hist, dim)
                    err_logs = self.err_eval(z_obs_out, z_tgt)

                    err_logs = self.accelerator.gather_for_metrics(err_logs)
                    err_logs = {
                        key: value.mean().item() for key, value in err_logs.items()
                    }
                    err_logs = {f"train_{k}": [v] for k, v in err_logs.items()}

                    self.logs_update(err_logs)

                if visual_out is not None:
                    for t in range(
                        self.cfg.num_hist, self.cfg.num_hist + self.cfg.num_pred
                    ):
                        img_pred_scores = eval_images(
                            visual_out[:, t - self.cfg.num_pred], obs["visual"][:, t]
                        )
                        img_pred_scores = self.accelerator.gather_for_metrics(
                            img_pred_scores
                        )
                        img_pred_scores = {
                            f"train_img_{k}_pred": [v.mean().item()]
                            for k, v in img_pred_scores.items()
                        }
                        self.logs_update(img_pred_scores)

                if visual_reconstructed is not None:
                    for t in range(obs["visual"].shape[1]):
                        img_reconstruction_scores = eval_images(
                            visual_reconstructed[:, t], obs["visual"][:, t]
                        )
                        img_reconstruction_scores = self.accelerator.gather_for_metrics(
                            img_reconstruction_scores
                        )
                        img_reconstruction_scores = {
                            f"train_img_{k}_reconstructed": [v.mean().item()]
                            for k, v in img_reconstruction_scores.items()
                        }
                        self.logs_update(img_reconstruction_scores)

                self.plot_samples(
                    obs["visual"],
                    visual_out,
                    visual_reconstructed,
                    self.epoch,
                    batch=i,
                    num_samples=self.num_reconstruct_samples,
                    phase="train",
                )

            loss_components = {f"train_{k}": [v] for k, v in loss_components.items()}
            self.logs_update(loss_components)

            interval = self.cfg.training.save_every_x_iterations
            if interval > 0:
                save_iteration = ((i + 1) % interval == 0 if
                                  self.cfg.training.get("research_track", None) is not None else
                                  i % interval == 0)
            else:
                save_iteration = False
            if save_iteration:
                self.logs_flash_iter(iteration=i)
                if self.cfg.training.get("research_track", None) is not None:
                    self.save_ckpt(partial_batch=i + 1)
                else:
                    self.save_ckpt()
        self._resume_batch = 0

    @torch.no_grad()
    def val(self):
        decoder_active = self.decoder_training_active()
        self.model.train_decoder = decoder_active
        self.model.eval()
        if len(self.train_traj_dset) > 0 and self.cfg.has_predictor:
            train_rollout_logs = self.openloop_rollout(
                self.train_traj_dset, mode="train"
            )
            train_rollout_logs = {
                f"train_{k}": [v] for k, v in train_rollout_logs.items()
            }
            self.logs_update(train_rollout_logs)
            val_rollout_logs = self.openloop_rollout(self.val_traj_dset, mode="val")
            val_rollout_logs = {
                f"val_{k}": [v] for k, v in val_rollout_logs.items()
            }
            self.logs_update(val_rollout_logs)

        self.accelerator.wait_for_everyone()
        for i, data in enumerate(
            tqdm(self.dataloaders["valid"], desc=f"Epoch {self.epoch} Valid")
        ):
            obs, act, state = data
            plot = i == 0
            self.model.eval()
            z_out, visual_out, visual_reconstructed, loss, loss_components = self.model(
                obs, act
            )

            if self.inverse_head is not None:
                self.inverse_head.eval()
                real_visual = self.model.encode_obs(obs)["visual"]
                inverse_loss, horizon_losses = self.inverse_head(real_visual, act)
                loss = loss + float(self.cfg.training.inverse_weight) * inverse_loss
                loss_components["inverse_loss"] = inverse_loss
                for horizon, value in horizon_losses.items():
                    loss_components["inverse_h{}".format(horizon)] = value
                loss_components["loss"] = loss

            loss = self.accelerator.gather_for_metrics(loss).mean()

            loss_components = self.accelerator.gather_for_metrics(loss_components)
            loss_components = {
                key: value.mean().item() for key, value in loss_components.items()
            }

            if decoder_active and plot:
                # only eval images when plotting due to speed
                if self.cfg.has_predictor:
                    z_obs_out, z_act_out = self.model.separate_emb(z_out)
                    z_gt = self.model.encode_obs(obs)
                    z_tgt = slice_trajdict_with_t(z_gt, start_idx=self.model.num_pred)

                    state_tgt = state[:, -self.model.num_hist :]  # (b, num_hist, dim)
                    err_logs = self.err_eval(z_obs_out, z_tgt)

                    err_logs = self.accelerator.gather_for_metrics(err_logs)
                    err_logs = {
                        key: value.mean().item() for key, value in err_logs.items()
                    }
                    err_logs = {f"val_{k}": [v] for k, v in err_logs.items()}

                    self.logs_update(err_logs)

                if visual_out is not None:
                    for t in range(
                        self.cfg.num_hist, self.cfg.num_hist + self.cfg.num_pred
                    ):
                        img_pred_scores = eval_images(
                            visual_out[:, t - self.cfg.num_pred], obs["visual"][:, t]
                        )
                        img_pred_scores = self.accelerator.gather_for_metrics(
                            img_pred_scores
                        )
                        img_pred_scores = {
                            f"val_img_{k}_pred": [v.mean().item()]
                            for k, v in img_pred_scores.items()
                        }
                        self.logs_update(img_pred_scores)

                if visual_reconstructed is not None:
                    for t in range(obs["visual"].shape[1]):
                        img_reconstruction_scores = eval_images(
                            visual_reconstructed[:, t], obs["visual"][:, t]
                        )
                        img_reconstruction_scores = self.accelerator.gather_for_metrics(
                            img_reconstruction_scores
                        )
                        img_reconstruction_scores = {
                            f"val_img_{k}_reconstructed": [v.mean().item()]
                            for k, v in img_reconstruction_scores.items()
                        }
                        self.logs_update(img_reconstruction_scores)

                self.plot_samples(
                    obs["visual"],
                    visual_out,
                    visual_reconstructed,
                    self.epoch,
                    batch=i,
                    num_samples=self.num_reconstruct_samples,
                    phase="valid",
                )
            loss_components = {f"val_{k}": [v] for k, v in loss_components.items()}
            self.logs_update(loss_components)

    def openloop_rollout(
        self, dset, num_rollout=10, rand_start_end=True, min_horizon=2, mode="train"
    ):
        np.random.seed(self.cfg.training.seed)
        min_horizon = min_horizon + self.cfg.num_hist
        plotting_dir = f"rollout_plots/e{self.epoch}_rollout"
        if self.accelerator.is_main_process:
            os.makedirs(plotting_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()
        logs = {}

        # rollout with both num_hist and 1 frame as context
        num_past = [(self.cfg.num_hist, ""), (1, "_1framestart")]

        # sample traj
        for idx in range(num_rollout):
            valid_traj = False
            while not valid_traj:
                traj_idx = np.random.randint(0, len(dset))
                obs, act, state, _ = dset[traj_idx]
                act = act.to(self.device)
                if rand_start_end:
                    if obs["visual"].shape[0] > min_horizon * self.cfg.frameskip + 1:
                        start = np.random.randint(
                            0,
                            obs["visual"].shape[0] - min_horizon * self.cfg.frameskip - 1,
                        )
                    else:
                        start = 0
                    max_horizon = (obs["visual"].shape[0] - start - 1) // self.cfg.frameskip
                    if max_horizon > min_horizon:
                        valid_traj = True
                        horizon = np.random.randint(min_horizon, max_horizon + 1)
                else:
                    valid_traj = True
                    start = 0
                    horizon = (obs["visual"].shape[0] - 1) // self.cfg.frameskip

            for k in obs.keys():
                obs[k] = obs[k][
                    start : 
                    start + horizon * self.cfg.frameskip + 1 : 
                    self.cfg.frameskip
                ]
            act = act[start : start + horizon * self.cfg.frameskip]
            act = rearrange(act, "(h f) d -> h (f d)", f=self.cfg.frameskip)

            obs_g = {}
            for k in obs.keys():
                obs_g[k] = obs[k][-1].unsqueeze(0).unsqueeze(0).to(self.device)
            z_g = self.model.encode_obs(obs_g)
            actions = act.unsqueeze(0)

            for past in num_past:
                n_past, postfix = past

                obs_0 = {}
                for k in obs.keys():
                    obs_0[k] = (
                        obs[k][:n_past].unsqueeze(0).to(self.device)
                    )  # unsqueeze for batch, (b, t, c, h, w)

                z_obses, z = self.model.rollout(obs_0, actions, known_observed_actions=True)
                if self.cfg.training.get("gradient_mode", None) is not None:
                    max_step = min(5, obs["visual"].shape[0] - n_past)
                    for future_step in range(1, max_step + 1):
                        frame_index = n_past - 1 + future_step
                        target_obs = {
                            key: value[frame_index:frame_index + 1].unsqueeze(0).to(self.device)
                            for key, value in obs.items()
                        }
                        target_visual = self.model.encode_obs(target_obs)["visual"]
                        predicted_visual = z_obses["visual"][:, frame_index:frame_index + 1]
                        raw_error = torch.mean((predicted_visual - target_visual) ** 2)
                        target_power = torch.mean(target_visual ** 2).clamp_min(1e-8)
                        normalized_error = raw_error / target_power
                        for key, value in (
                            (f"z_visual_err_rollout_h{future_step}{postfix}", raw_error),
                            (f"z_visual_relative_err_rollout_h{future_step}{postfix}", normalized_error),
                        ):
                            logs.setdefault(key, []).append(value)
                        if mode == "val" and self.accelerator.is_main_process:
                            with open("rollout_horizon.jsonl", "a", encoding="utf-8") as stream:
                                stream.write(json.dumps({
                                    "epoch": self.epoch, "trajectory_index": int(traj_idx),
                                    "start_frame": int(start), "context_frames": int(n_past),
                                    "future_step": future_step,
                                    "visual_mse": float(raw_error.item()),
                                    "visual_relative_mse": float(normalized_error.item()),
                                }) + "\n")
                z_obs_last = slice_trajdict_with_t(z_obses, start_idx=-1, end_idx=None)
                div_loss = self.err_eval_single(z_obs_last, z_g)

                for k in div_loss.keys():
                    log_key = f"z_{k}_err_rollout{postfix}"
                    if log_key in logs:
                        logs[f"z_{k}_err_rollout{postfix}"].append(
                            div_loss[k]
                        )
                    else:
                        logs[f"z_{k}_err_rollout{postfix}"] = [
                            div_loss[k]
                        ]

                if self.cfg.has_decoder:
                    visuals = self.model.decode_obs(z_obses)[0]["visual"]
                    imgs = torch.cat([obs["visual"], visuals[0].cpu()], dim=0)
                    self.plot_imgs(
                        imgs,
                        obs["visual"].shape[0],
                        f"{plotting_dir}/e{self.epoch}_{mode}_{idx}{postfix}.png",
                    )
        logs = {
            key: sum(values) / len(values) for key, values in logs.items() if values
        }
        return logs

    def logs_update(self, logs):
        for key, value in logs.items():
            # Rollout metrics can be lists of scalar tensors. Summing those
            # directly leaves a Tensor in epoch_log, which W&B accepts but
            # json.dumps in logs_flash cannot serialize.
            if torch.is_tensor(value):
                value = value.detach().cpu().reshape(-1).tolist()
            elif isinstance(value, np.ndarray):
                value = value.reshape(-1).tolist()
            elif np.isscalar(value):
                value = [value]
            scalars = [
                float(item.detach().cpu().item()) if torch.is_tensor(item)
                else float(item)
                for item in value
            ]
            if not scalars:
                continue
            count, total = self.epoch_log.get(key, (0, 0.0))
            self.epoch_log[key] = (
                count + len(scalars),
                total + sum(scalars),
            )

    def logs_flash(self, step):
        epoch_log = OrderedDict()
        for key, value in self.epoch_log.items():
            count, sum = value
            to_log = sum / count
            epoch_log[key] = to_log
        epoch_log["epoch"] = step
        log.info(f"Epoch {self.epoch}  Training loss: {epoch_log['train_loss']:.4f}  \
                Validation loss: {epoch_log['val_loss']:.4f}")

        if self.accelerator.is_main_process:
            self.wandb_run.log(epoch_log)
            with open("epoch_metrics.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_log) + "\n")
        self.epoch_log = OrderedDict()

    def logs_flash_iter(self, iteration):
        iter_log = OrderedDict()
        for key, value in self.epoch_log.items():
            count, sum = value
            to_log = sum / count
            iter_log[key] = to_log
        iter_log["iter"] = iteration
        iter_log["epoch"] = self.epoch

        if self.accelerator.is_main_process:
            self.wandb_run.log(iter_log)

    def plot_samples(
        self,
        gt_imgs,
        pred_imgs,
        reconstructed_gt_imgs,
        epoch,
        batch,
        num_samples=2,
        phase="train",
    ):
        """
        input:  gt_imgs, reconstructed_gt_imgs: (b, num_hist + num_pred, 3, img_size, img_size)
                pred_imgs: (b, num_hist, 3, img_size, img_size)
        output:   imgs: (b, num_frames, 3, img_size, img_size)
        """
        num_frames = gt_imgs.shape[1]
        # sample num_samples images
        gt_imgs, pred_imgs, reconstructed_gt_imgs = sample_tensors(
            [gt_imgs, pred_imgs, reconstructed_gt_imgs],
            num_samples,
            indices=list(range(num_samples))[: gt_imgs.shape[0]],
        )

        num_samples = min(num_samples, gt_imgs.shape[0])

        # fill in blank images for frameskips
        if pred_imgs is not None:
            pred_imgs = torch.cat(
                (
                    torch.full(
                        (num_samples, self.model.num_pred, *pred_imgs.shape[2:]),
                        -1,
                        device=self.device,
                    ),
                    pred_imgs,
                ),
                dim=1,
            )
        else:
            pred_imgs = torch.full(gt_imgs.shape, -1, device=self.device)

        pred_imgs = rearrange(pred_imgs, "b t c h w -> (b t) c h w")
        gt_imgs = rearrange(gt_imgs, "b t c h w -> (b t) c h w")
        reconstructed_gt_imgs = rearrange(
            reconstructed_gt_imgs, "b t c h w -> (b t) c h w"
        )
        imgs = torch.cat([gt_imgs, pred_imgs, reconstructed_gt_imgs], dim=0)

        if self.accelerator.is_main_process:
            os.makedirs(phase, exist_ok=True)
        self.accelerator.wait_for_everyone()

        self.plot_imgs(
            imgs,
            num_columns=num_samples * num_frames,
            img_name=f"{phase}/{phase}_e{str(epoch).zfill(5)}_b{batch}.png",
        )

    def plot_imgs(self, imgs, num_columns, img_name):
        utils.save_image(
            imgs,
            img_name,
            nrow=num_columns,
            normalize=True,
            value_range=(-1, 1),
        )


@hydra.main(config_path="conf", config_name="train")
def main(cfg: OmegaConf):
    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
