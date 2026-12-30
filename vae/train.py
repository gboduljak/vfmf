import os
from copy import deepcopy
from functools import partial
from logging import Logger
from pathlib import Path
from typing import List

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchinfo import summary
from torchvision.transforms import Compose

from datasets.cityscapes import CityscapesFrameDataset
from datasets.ilsvrc import ILSVRC
from datasets.kubric import KubricDataset
from ddp import cleanup, setup_ddp
from log import create_logger
from models.dino_raw_vae import DINORawVAE
from recipe import load_frames, sample_frame
from scheduler import LinearWarmupScheduler
from seed import seed_everything, worker_init_function
from transforms import transform_train

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def save(
    path: Path,
    model: DINORawVAE,
    ema: DINORawVAE,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR | LinearWarmupScheduler,
    epoch: int,
    step: int,
    best_val_l2: float,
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
            "best_val_l2": best_val_l2,
            **wandb_info,
        },
        path,
    )


def training_step(model: DDP, deterministic: bool, batch: List[torch.Tensor], device: torch.device):
    rgb, *_ = batch
    rgb = rgb.to(device)
    return model(rgb, deterministic)


@torch.inference_mode()
def evaluation_step(model: DINORawVAE, deterministic: bool, batch: List[torch.Tensor], device: torch.device):
    rgb, *_ = batch
    rgb = rgb.to(device)
    out = model(rgb, deterministic)
    _, h, w, d = out.sample.shape
    l2 = (-out.ll / (h * w * d)).mean()
    nll = -out.ll.mean()
    kl = out.kl.mean()
    return l2, nll, kl


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    for (_, p_e), (_, p_m) in zip(ema_model.named_parameters(), model.named_parameters()):
        p_e.mul_(decay)
        p_e.add_(p_m.data, alpha=1 - decay)


def evaluate(
    model: DINORawVAE,
    val_dataloader: DataLoader,
    deterministic: bool,
    mixed_precision: bool,
    device: torch.device,
):
    num_examples = 0
    running_l2, running_nll, running_kl = 0, 0, 0
    for batch in val_dataloader:
        x, *_ = batch
        b = x.shape[0]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=mixed_precision):
            l2, nll, kl = evaluation_step(model, deterministic, batch, device)
        running_l2 += l2 * b
        running_nll += nll * b
        running_kl += kl * b
        num_examples += b
    return running_l2 / num_examples, running_nll / num_examples, running_kl / num_examples


def train(
    model: DDP,
    ema: DINORawVAE,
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
    best_val_l2: float,
    checkpoint_path: Path,
):
    wandb = None
    if cfg.training.wandb:
        import wandb as _wandb
        wandb = _wandb

    model.train()
    ema.eval()
    optimizer.zero_grad()
    step = initial_step
    deterministic = cfg.objective == "AE"

    if rank == 0:
        logger.info(f"deterministic: {deterministic}")

    for epoch in range(initial_epoch, cfg.training.epochs):
        train_sampler.set_epoch(epoch)
        for batch in train_dataloader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cfg.training.mixed_precision):
                out = training_step(model, deterministic, batch, device)
                loss = -out.elbo.mean() / cfg.training.accumulation_steps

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
                step_kl = out.kl.mean()
                step_nll = -out.ll.mean()
                _, h, w, d = out.sample.shape
                step_l2 = (-out.ll / (h * w * d)).mean()
                logger.info(f"[epoch={epoch:04d}, step={step:08d}] loss={step_loss:.8f}")
                if wandb is not None and rank == 0:
                    wandb.log(
                        {
                            "train_loss": step_loss,
                            "train_kl": step_kl,
                            "train_nll": step_nll,
                            "train_l2": step_l2,
                            "lr": optimizer.param_groups[0]["lr"],
                        },
                        step=step,
                    )

            step += 1

        if epoch % cfg.training.ckpt_every_epochs == 0 and rank == 0:
            save(
                checkpoint_path / "current.pt",
                model.module,
                ema,
                optimizer,
                scheduler,
                epoch,
                step,
                best_val_l2,
                cfg,
            )
            logger.info(f"saved checkpoint to {checkpoint_path}")

        if epoch % cfg.training.evaluate_every_epochs == 0:
            model.eval()
            torch.cuda.empty_cache()
            l2, nll, kl = evaluate(
                model.module,
                val_dataloader,
                deterministic,
                cfg.training.mixed_precision,
                device,
            )
            torch.cuda.empty_cache()
            model.train()

            dist.all_reduce(l2, op=dist.ReduceOp.AVG)
            dist.all_reduce(nll, op=dist.ReduceOp.AVG)
            dist.all_reduce(kl, op=dist.ReduceOp.AVG)

            if rank == 0:
                logger.info(f"[epoch={epoch}] l2={l2.item():.6f} nll={nll.item():.4f} kl={kl.item():.4f}")
                if l2 < best_val_l2:
                    best_val_l2 = l2.item()
                    save(
                        checkpoint_path / "best.pt",
                        model.module,
                        ema,
                        optimizer,
                        scheduler,
                        epoch,
                        step,
                        best_val_l2,
                        cfg,
                    )
                    logger.info(f"saved best checkpoint to {checkpoint_path}")
                if wandb is not None:
                    wandb.log({"val_l2": l2.item(), "val_nll": nll.item(), "val_kl": kl.item()}, step=step)

            dist.barrier()


CONFIG_PATH = os.environ.get("CONFIG_PATH", str(Path(__file__).resolve().parent / "configs"))
CONFIG_NAME = os.environ.get("CONFIG_NAME", "cityscapes.yaml")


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
    os.makedirs(checkpoint_dir, exist_ok=True)
    logger = create_logger(experiment_dir, rank)
    logger.info(f"experiment directory: {experiment_dir}")

    initial_epoch = 0
    initial_step = 0
    best_val_l2 = 1e9

    model = DINORawVAE(**cfg.model)
    ema = deepcopy(model).to(device)
    for p in ema.parameters():
        p.requires_grad = False
    if rank == 0:
        summary(model.vae, depth=3)

    ckpt = None
    if "resume" in cfg:
        ckpt = torch.load(cfg.resume.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        logger.info(f"restored ckpt: {cfg.resume.ckpt}")
        initial_epoch = ckpt["epoch"] + 1
        initial_step = ckpt["step"] + 1
        best_val_l2 = ckpt["best_val_l2"]

    if cfg.training.wandb and rank == 0:
        import wandb
        init_kwargs = {"project": "vfmf-vae", "config": OmegaConf.to_container(cfg, resolve=True)}
        if ckpt is not None and cfg.resume.get("wandb", False):
            init_kwargs.update(resume="must", id=ckpt["wandb"]["run"]["id"])
        wandb.init(**init_kwargs)

    model = DDP(model.to(device))
    ema = ema.to(device)

    train_transform = Compose([sample_frame(), load_frames(), transform_train(**cfg.transforms.train)])
    val_transform = Compose([load_frames(), transform_train(**cfg.transforms.validation)])

    dataset_name = cfg.get("dataset", "kubric" if "suite" in cfg.data else "cityscapes")
    if dataset_name == "kubric":
        train_dataset = KubricDataset(**cfg.data, transform=train_transform, split="train")
        val_dataset = KubricDataset(**cfg.data, transform=val_transform, split="validation")
    elif dataset_name == "imagenet":
        train_dataset = ILSVRC(**cfg.data, transform=train_transform, split="train")
        val_split = "test" if (Path(cfg.data.dataset_root) / "test" / "images").is_dir() else "val"
        val_dataset = ILSVRC(**cfg.data, transform=val_transform, split=val_split)
    elif dataset_name == "cityscapes":
        train_dataset = CityscapesFrameDataset(**cfg.data, transform=train_transform, split="train")
        val_dataset = CityscapesFrameDataset(**cfg.data, transform=val_transform, split="test", size_limit=15000)
    else:
        raise ValueError(f"Unsupported dataset {dataset_name!r}")

    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    batch_size = int(cfg.training.effective_batch_size / (world_size * cfg.training.accumulation_steps))
    if batch_size < 1:
        raise ValueError(
            f"Local batch size must be >= 1, got {batch_size} "
            f"(effective_batch_size={cfg.training.effective_batch_size}, "
            f"world_size={world_size}, accumulation_steps={cfg.training.accumulation_steps})"
        )

    loader_kwargs = (
        {"persistent_workers": True, "prefetch_factor": 2}
        if cfg.training.num_workers > 0
        else {}
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=cfg.training.num_workers,
        worker_init_fn=partial(worker_init_function, global_rank=rank),
        drop_last=True,
        pin_memory=True,
        **loader_kwargs,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=cfg.training.validation_batch_size,
        sampler=val_sampler,
        num_workers=cfg.training.num_workers,
        worker_init_fn=partial(worker_init_function, global_rank=rank),
        **({"prefetch_factor": 2} if cfg.training.num_workers > 0 else {}),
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
        best_val_l2,
        checkpoint_dir,
    )
    cleanup()


if __name__ == "__main__":
    main()
