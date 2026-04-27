"""Training loop with mixed precision, early stopping and resuming."""

from __future__ import annotations

import random
from dataclasses import replace

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from vnsum.config import Config
from vnsum.data.dataset import Batch
from vnsum.data.tokenizer import PAD_ID
from vnsum.model.masks import padding_mask, target_mask
from vnsum.model.seq2seq import Seq2SeqTransformer
from vnsum.training.checkpoint import load_checkpoint, save_checkpoint
from vnsum.training.schedule import noam_scheduler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


class Trainer:
    """Writes to ``runs/<name>/``: best.pt (for inference), last.pt (to resume), TensorBoard."""

    def __init__(self, config: Config, model: Seq2SeqTransformer, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.model = model.to(device)
        # Kaggle offers 2 GPUs. The wrapper splits each batch; `model` stays the plain module.
        parallel = device.type == "cuda" and torch.cuda.device_count() > 1
        self.forward_model = nn.DataParallel(self.model) if parallel else self.model

        train = config.train
        self.use_amp = train.amp and device.type == "cuda"
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=PAD_ID, label_smoothing=train.label_smoothing
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1.0,  # multiplied by the Noam schedule
            betas=(0.9, 0.98),
            eps=1e-5,
            weight_decay=train.weight_decay,
        )
        self.scheduler = noam_scheduler(self.optimizer, config.model.d_model, train.warmup_steps)
        self.scaler = torch.amp.GradScaler(device.type, enabled=self.use_amp)

        self.next_epoch = 0
        self.best_val_loss = float("inf")
        self.epochs_without_improvement = 0

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> None:
        train = self.config.train
        with SummaryWriter(str(self.config.run_dir)) as writer:
            while self.next_epoch < train.epochs:
                if self.epochs_without_improvement >= train.patience:
                    print(f"No improvement for {train.patience} epochs, stopping.")
                    break
                epoch = self.next_epoch
                train_loss = self.train_epoch(train_loader)
                val_loss = self.validate(val_loader)
                writer.add_scalar("loss/train", train_loss, epoch)
                writer.add_scalar("loss/val", val_loss, epoch)
                improved = self._finish_epoch(val_loss)
                note = " (best so far)" if improved else ""
                print(f"epoch {epoch}: train {train_loss:.4f}  val {val_loss:.4f}{note}")

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        accumulate = self.config.train.grad_accum_steps
        total = 0.0
        progress = tqdm(loader, desc=f"epoch {self.next_epoch} train")
        for index, batch in enumerate(progress, start=1):
            loss, aux_loss = self._losses(batch)
            objective = loss + self.config.train.aux_loss_weight * aux_loss
            self.scaler.scale(objective / accumulate).backward()
            if index % accumulate == 0 or index == len(loader):
                self._optimizer_step()
            total += objective.item()
            progress.set_postfix(loss=f"{total / index:.4f}")
        return total / len(loader)

    @torch.inference_mode()
    def validate(self, loader: DataLoader) -> float:
        """Mean cross-entropy, without entity hints because inference has none either."""
        self.model.eval()
        total = 0.0
        for batch in tqdm(loader, desc=f"epoch {self.next_epoch} val"):
            total += self._losses(replace(batch, entity_mask=None))[0].item()
        return total / len(loader)

    def resume(self) -> None:
        """Continue from last.pt, including optimizer state and early-stopping counters."""
        state = load_checkpoint(self.config.run_dir / "last.pt")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.next_epoch = state["next_epoch"]
        self.best_val_loss = state["best_val_loss"]
        self.epochs_without_improvement = state["epochs_without_improvement"]

    def _losses(self, batch: Batch) -> tuple[Tensor, Tensor]:
        batch = batch.to(self.device)
        decoder_input, labels = batch.target[:, :-1], batch.target[:, 1:]
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            output = self.forward_model(
                batch.source,
                decoder_input,
                padding_mask(batch.source, PAD_ID),
                target_mask(decoder_input, PAD_ID),
                batch.entity_mask,
            )
            loss = self.criterion(output.logits.flatten(0, 1), labels.flatten())
        return loss, output.aux_loss.mean()  # one auxiliary loss per GPU

    def _optimizer_step(self) -> None:
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.max_grad_norm)
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        # The scaler skips the step and lowers its scale when gradients overflowed.
        if self.scaler.get_scale() >= scale:
            self.scheduler.step()

    def _finish_epoch(self, val_loss: float) -> bool:
        improved = val_loss < self.best_val_loss
        if improved:
            self.best_val_loss = val_loss
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        epoch, self.next_epoch = self.next_epoch, self.next_epoch + 1

        run_dir = self.config.run_dir
        if improved:
            save_checkpoint(
                run_dir / "best.pt", self.config, self.model, epoch=epoch, val_loss=val_loss
            )
        save_checkpoint(
            run_dir / "last.pt",
            self.config,
            self.model,
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            scaler=self.scaler.state_dict(),
            next_epoch=self.next_epoch,
            best_val_loss=self.best_val_loss,
            epochs_without_improvement=self.epochs_without_improvement,
        )
        return improved
