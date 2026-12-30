import os
from collections import OrderedDict
from copy import deepcopy
from functools import partial
from logging import Logger
from pathlib import Path

import einops
import hydra
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchdiffeq import odeint
from torchinfo import summary
from torchvision.transforms import Compose

from datasets.cityscapes import Cityscapes
from datasets.kubric import KubricDataset
from ddp import cleanup, setup_ddp
from log import create_logger
from models.autoregressive_dino_foresight_latent import AutoregressiveDINOForesightLatent
from recipe import (
    load_frames,
    sample_train_dino_foresight,
    sample_train_dino_foresight_variable_length,
    sample_val_dino_foresight,
)
from scheduler import LinearWarmupScheduler
from seed import seed_everything, worker_init_function
from transforms import transform_train
from visualization import visualize_dino_features_pca_single_pil

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def save(
    path: Path,
    model: AutoregressiveDINOForesightLatent,
    ema: AutoregressiveDINOForesightLatent,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR | LinearWarmupScheduler,
    epoch: int,
    step: int,
    cfg: DictConfig,
):
    wandb_info = {}
    if cfg.training.wandb:
        import wandb
        wandb_info = {"wandb": {"run": {"id": wandb.run.id, "name": wandb.run.name}}}

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            **wandb_info,
        },
        path,
    )


def training_step(
    velocity_module: DDP,
    batch,
    mixed_precision: bool,
    recipe: str,
    min_sequence_length: int,
    max_sequence_length: int,
    device: torch.device,
):
    x, *_ = batch
    x = x.to(device)
    if recipe == "dino_foresight_variable_length":
        t_len = np.random.randint(min_sequence_length, max_sequence_length + 1)
    else:
        t_len = max_sequence_length
    x = x[:, -t_len:, ...]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=mixed_precision):
        with torch.inference_mode():
            f = velocity_module.module.encode(x)
        b = f.shape[0]
        f_ctx, f_tgt = f[:, :-1, ...], f[:, -1:, ...]
        t = torch.rand(size=[b], device=f.device)
        x1 = f_tgt
        x0 = torch.randn_like(x1)
        xt = (1 - t).view((b, 1, 1, 1, 1)) * x0 + t.view((b, 1, 1, 1, 1)) * x1
        v = velocity_module(f_ctx, xt, t)
        return F.mse_loss(v, x1 - x0)


@torch.inference_mode()
def sample(velocity: AutoregressiveDINOForesightLatent, f_ctx: torch.Tensor, steps: int = 10, method: str = "euler"):
    b, _, h, w, d = f_ctx.shape
    f0 = torch.randn((b, 1, h, w, d), device=f_ctx.device)
    t = torch.linspace(0.0, 1.0, steps, device=f_ctx.device)
    f_traj = odeint(lambda t_, f_t: velocity.forward(f_ctx, f_t, t_.expand(b)), f0, t, method=method)
    return f_traj[-1], f_traj


def evaluation_step(velocity: AutoregressiveDINOForesightLatent, batch, device: torch.device):
    x, *_ = batch
    num_samples, num_steps = 8, 10
    x = x.to(device)
    with torch.inference_mode():
        f = velocity.encode(x)
    f_ctx, f_tgt = f[:, :-1, ...], f[:, [-1], ...]
    f_preds = torch.stack([sample(velocity, f_ctx, num_steps)[0] for _ in range(num_samples)])
    f_preds = einops.rearrange(f_preds, "k b 1 h w d -> b k 1 h w d")
    f_mean_pred = torch.mean(f_preds, dim=1)
    mean_future_mse = F.mse_loss(f_mean_pred, f_tgt)
    f_tgt_rep = einops.repeat(f_tgt, "b 1 h w d -> b k 1 h w d", k=num_samples)
    per_sample_mse = F.mse_loss(f_preds, f_tgt_rep, reduction="none").mean(dim=[2, 3, 4, 5])
    return mean_future_mse, per_sample_mse.min(dim=1).values.mean(dim=0), per_sample_mse.mean()


@torch.no_grad()
def update_ema(ema_model, model, decay: float = 0.9999):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def evaluate(model: AutoregressiveDINOForesightLatent, val_dataloader: DataLoader, device: torch.device):
    num_examples = 0
    running_future_mse, running_min_of_k_mse, running_mean_of_k_mse = 0, 0, 0
    for batch in val_dataloader:
        b = batch[0].shape[0]
        mean_future_mse, min_of_k_mse, mean_of_k_mse = evaluation_step(model, batch, device)
        running_future_mse += mean_future_mse * b
        running_min_of_k_mse += min_of_k_mse * b
        running_mean_of_k_mse += mean_of_k_mse * b
        num_examples += b
    return (
        running_future_mse / num_examples,
        running_min_of_k_mse / num_examples,
        running_mean_of_k_mse / num_examples,
    )


@torch.inference_mode()
def plot_samples(model: AutoregressiveDINOForesightLatent, batch, device: torch.device):
    num_samples, num_steps = 4, 10
    x, *_ = batch
    f = model.encode(x.to(device))
    f_ctx, f_tgt = f[:, :-1, ...], f[:, [-1], ...]
    f_preds = torch.stack([sample(model, f_ctx, num_steps)[0] for _ in range(num_samples)])
    f_preds = einops.rearrange(f_preds, "k b 1 h w d -> b k 1 h w d")
    f_mean_pred = torch.mean(f_preds, dim=1)
    x_preds = einops.rearrange(f_preds, "b k 1 h w d -> b k h w d")
    return visualize_dino_features_pca_single_pil(
        f_ctx.cpu(), f_tgt.cpu(), f_mean_pred.cpu(), x_preds.cpu()
    )


def train(
    model: DDP,
    ema: AutoregressiveDINOForesightLatent,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR | LinearWarmupScheduler,
    train_dataloader: DataLoader,
    train_sampler: DistributedSampler,
    val_dataloader: DataLoader,
    cfg: DictConfig,
    device: torch.device,
    logger: Logger,
    rank: int,
    initial_epoch: int,
    initial_step: int,
    checkpoint_path: Path,
    samples_path: Path,
    recipe: str,
    min_sequence_length: int,
    max_sequence_length: int,
):
    wandb = None
    if cfg.training.wandb:
        import wandb as _wandb
        wandb = _wandb

    model.train()
    ema.eval()
    optimizer.zero_grad()
    step = initial_step
    mixed_precision = cfg.training.get("mixed_precision", True)

    for epoch in range(initial_epoch, cfg.training.epochs):
        train_sampler.set_epoch(epoch)
        for batch in train_dataloader:
            if cfg.objective != "CFM":
                raise NotImplementedError(cfg.objective)
            loss = training_step(
                model,
                batch,
                mixed_precision,
                recipe,
                min_sequence_length,
                max_sequence_length,
                device,
            )
            loss = loss / cfg.training.accumulation_steps
            loss.backward()

            should_step = (
                True
                if cfg.training.accumulation_steps == 1
                else ((step + 1) % cfg.training.accumulation_steps == 0)
            )
            if should_step:
                if "clip_grad_norm" in cfg.training:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.clip_grad_norm)
                optimizer.step()
                update_ema(ema, model.module)
                scheduler.step()
                optimizer.zero_grad()

            if step % cfg.training.log_every_steps == 0:
                step_loss = loss * cfg.training.accumulation_steps
                logger.info(f"[epoch={epoch:04d}, step={step:08d}] loss={step_loss:.8f}")
                if wandb is not None and rank == 0:
                    wandb.log({"train_loss": step_loss, "lr": optimizer.param_groups[0]["lr"]}, step=step)

            step += 1

        if rank == 0:
            save(checkpoint_path / "current.pt", model.module, ema, optimizer, scheduler, epoch, step, cfg)
            logger.info(f"saved checkpoint to {checkpoint_path}")
        dist.barrier()

        if epoch % cfg.training.ckpt_every_epochs == 0:
            if rank == 0:
                save(
                    checkpoint_path / f"epoch={epoch:04d}.pt",
                    model.module,
                    ema,
                    optimizer,
                    scheduler,
                    epoch,
                    step,
                    cfg,
                )
            dist.barrier()

        if epoch % cfg.training.evaluate_every_epochs == 0:
            model.eval()
            mean_future_mse, min_of_k_mse, mean_of_k_mse = evaluate(model.module, val_dataloader, device)
            model.train()
            dist.all_reduce(mean_future_mse, op=dist.ReduceOp.AVG)
            dist.all_reduce(min_of_k_mse, op=dist.ReduceOp.AVG)
            dist.all_reduce(mean_of_k_mse, op=dist.ReduceOp.AVG)
            if rank == 0:
                logger.info(
                    f"[epoch={epoch}] mean_future_mse={mean_future_mse.item():.6f} "
                    f"min_of_k_mse={min_of_k_mse.item():.6f} mean_of_k_mse={mean_of_k_mse.item():.6f}"
                )
                if wandb is not None:
                    wandb.log(
                        {
                            "val_mean_future_mse": mean_future_mse.item(),
                            "val_min_of_k_mse": min_of_k_mse.item(),
                            "val_mean_of_k_mse": mean_of_k_mse.item(),
                        },
                        step=step,
                    )
            dist.barrier()

        if epoch % cfg.training.sample_every_epochs == 0:
            for batch in val_dataloader:
                break
            samples = plot_samples(model.module, batch, device)
            (samples_path / f"rank={rank}").mkdir(exist_ok=True, parents=True)
            samples.save(samples_path / f"rank={rank}" / f"{step}.jpg")
            if wandb is not None and rank == 0:
                wandb.log({"val_samples": wandb.Image(samples)})
            dist.barrier()


CONFIG_PATH = os.environ.get(
    "CONFIG_PATH", str(Path(__file__).resolve().parent / "configs" / "cityscapes")
)
CONFIG_NAME = os.environ.get("CONFIG_NAME", "vfmf_vae.yaml")


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg: DictConfig):
    rank, world_size, _, device = setup_ddp()
    seed_everything(cfg.training.seed)

    if rank == 0:
        print("--- Configuration ---")
        print(OmegaConf.to_yaml(cfg))
        print("---------------------")

    experiment_dir = Path(cfg.experiment_path) / cfg.name
    checkpoint_dir = experiment_dir / "checkpoints"
    samples_dir = experiment_dir / "samples"
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(samples_dir, exist_ok=True)
    logger = create_logger(experiment_dir, rank)
    logger.info(f"experiment directory: {experiment_dir}")

    initial_epoch = 0
    initial_step = 0
    model = AutoregressiveDINOForesightLatent(**cfg.model, vae=cfg.vae)
    ema = deepcopy(model).to(device)
    for p in ema.parameters():
        p.requires_grad = False
    if rank == 0:
        summary(model.transformer, depth=3)

    ckpt = None
    if "resume" in cfg:
        ckpt = torch.load(cfg.resume.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        logger.info(f"restored ckpt: {cfg.resume.ckpt}")
        initial_epoch = ckpt["epoch"] + 1
        initial_step = ckpt["step"] + 1

    if cfg.training.wandb and rank == 0:
        import wandb
        init_kwargs = {"project": "vfmf", "config": OmegaConf.to_container(cfg, resolve=True)}
        if ckpt is not None and cfg.resume.get("wandb", False):
            init_kwargs.update(resume="must", id=ckpt["wandb"]["run"]["id"])
        wandb.init(**init_kwargs)

    model = DDP(model.to(device))
    ema = ema.to(device)

    recipe = cfg.recipe.name
    if recipe == "dino_foresight":
        train_transform = Compose([
            sample_train_dino_foresight(sequence_length=cfg.model.sequence_length),
            load_frames(convert_to_rgb=True),
            transform_train(**cfg.transforms.train),
        ])
        min_sequence_length = cfg.model.sequence_length
        max_sequence_length = cfg.model.sequence_length
    else:
        min_sequence_length = cfg.recipe.min_sequence_length
        max_sequence_length = cfg.recipe.max_sequence_length
        train_transform = Compose([
            sample_train_dino_foresight_variable_length(max_sequence_length=cfg.recipe.max_sequence_length),
            load_frames(convert_to_rgb=True),
            transform_train(**cfg.transforms.train),
        ])

    val_transform = Compose([
        sample_val_dino_foresight(sequence_length=cfg.model.sequence_length),
        load_frames(convert_to_rgb=True),
        transform_train(**cfg.transforms.validation),
    ])

    if "suite" not in cfg.data:
        train_dataset = Cityscapes(**cfg.data, transform=train_transform, split="train")
        val_dataset = Cityscapes(**cfg.data, transform=val_transform, split="test")
    else:
        train_dataset = KubricDataset(**cfg.data, transform=train_transform, split="train")
        val_dataset = KubricDataset(**cfg.data, transform=val_transform, split="validation")

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    batch_size = int(cfg.training.effective_batch_size / (world_size * cfg.training.accumulation_steps))
    if batch_size < 1:
        raise ValueError(
            f"Local batch size must be >= 1, got {batch_size} "
            f"(effective_batch_size={cfg.training.effective_batch_size}, "
            f"world_size={world_size}, accumulation_steps={cfg.training.accumulation_steps})"
        )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=cfg.training.num_workers,
        worker_init_fn=partial(worker_init_function, global_rank=rank),
        drop_last=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        num_workers=cfg.training.num_workers,
        worker_init_fn=partial(worker_init_function, global_rank=rank),
    )

    logger.info(f"num_steps_per_epoch: {len(train_dataloader)}, local_batch_size: {batch_size}")

    optimizer = AdamW(model.parameters(), lr=cfg.training.lr)
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "reset_lr" in cfg.resume:
            for pg in optimizer.param_groups:
                pg["lr"] = cfg.resume.reset_lr
    else:
        update_ema(ema, model.module, decay=0)

    if cfg.training.lr_scheduler.name == "cosine":
        scheduler = CosineAnnealingLR(optimizer=optimizer, T_max=cfg.training.steps)
    elif cfg.training.lr_scheduler.name == "linear_warmup":
        scheduler = LinearWarmupScheduler(
            optimizer=optimizer,
            warmup_steps=cfg.training.lr_scheduler.warmup_steps,
            lr_max=cfg.training.lr,
        )
    else:
        raise NotImplementedError(cfg.training.lr_scheduler.name)

    if ckpt is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    train(
        model,
        ema,
        optimizer,
        scheduler,
        train_dataloader,
        train_sampler,
        val_dataloader,
        cfg,
        device,
        logger,
        rank,
        initial_epoch,
        initial_step,
        checkpoint_dir,
        samples_dir,
        recipe,
        min_sequence_length,
        max_sequence_length,
    )
    cleanup()


if __name__ == "__main__":
    main()
