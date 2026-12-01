
from pathlib import Path
from typing import Optional

import random
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from momentfm import MOMENTPipeline
from tqdm.auto import tqdm


class _ToolkitWindowDataset(Dataset):
    """
    Internal adapter between ThreeWToolkit DatasetOutputs
    and PyTorch Dataset.

    Each DatasetOutputs item represents an event/file.
    Its signal DataFrame contains all windows, organized
    through a MultiIndex (window, variable).
    """

    def __init__(self, dataset, window_size: int):
        self.window_size = window_size
        self.events = []
        self.window_counts = []

        self.n_channels = None
        self.variables = None

        for event_idx in range(len(dataset)):

            if event_idx % 10 == 0:
                print(
                    f"[DATASET] Processando evento "
                    f"{event_idx + 1}/{len(dataset)}",
                    flush=True,
                )

            event = dataset[event_idx]
            signal = event.signal

            if not isinstance(signal, pd.DataFrame):
                raise TypeError(
                    f"Event {event_idx}: expected pandas DataFrame, "
                    f"got {type(signal).__name__}."
                )

            if not isinstance(signal.index, pd.MultiIndex):
                raise ValueError(
                    f"Event {event_idx}: signal must have a MultiIndex."
                )

            if list(signal.index.names) != ["window", "variable"]:
                raise ValueError(
                    f"Event {event_idx}: expected MultiIndex names "
                    "['window', 'variable'], got "
                    f"{signal.index.names}."
                )

            if signal.shape[1] != window_size:
                raise ValueError(
                    f"Event {event_idx}: expected window size "
                    f"{window_size}, got {signal.shape[1]}."
                )

            variables = signal.index.get_level_values(
                "variable"
            ).unique().tolist()

            n_channels = len(variables)

            if n_channels == 0:
                raise ValueError(f"Event {event_idx}: no variables found.")

            if self.n_channels is None:
                self.n_channels = n_channels
                self.variables = variables
            else:
                if n_channels != self.n_channels:
                    raise ValueError(
                        f"Event {event_idx}: inconsistent channel count."
                    )

                if variables != self.variables:
                    raise ValueError(
                        f"Event {event_idx}: inconsistent variable order."
                    )

            n_rows = len(signal)

            if n_rows % n_channels != 0:
                raise ValueError(
                    f"Event {event_idx}: number of rows ({n_rows}) "
                    f"is not divisible by channels ({n_channels})."
                )

            n_windows = n_rows // n_channels

            # Ensure that rows are ordered by window and variable.
            variable_values = signal.index.get_level_values(
                "variable"
            ).to_numpy()

            expected_variables = np.tile(
                np.asarray(variables, dtype=object),
                n_windows,
            )

            if not np.array_equal(
                variable_values,
                expected_variables,
            ):
                raise ValueError(
                    f"Event {event_idx}: unexpected variable ordering "
                    "inside windows."
                )

            window_values = signal.index.get_level_values(
                "window"
            ).to_numpy()

            unique_windows = signal.index.get_level_values(
                "window"
            ).unique().to_numpy()

            expected_windows = np.repeat(
                unique_windows,
                n_channels,
            )

            if not np.array_equal(window_values, expected_windows):
                raise ValueError(
                    f"Event {event_idx}: rows are not grouped "
                    "by window."
                )

            self.events.append(signal)
            self.window_counts.append(n_windows)

        if not self.events:
            raise ValueError("The supplied dataset is empty.")

        self.cumulative_counts = np.cumsum(self.window_counts)
        self.total_windows = int(self.cumulative_counts[-1])

    def __len__(self):
        return self.total_windows

    def __getitem__(self, idx):
        if idx < 0 or idx >= self.total_windows:
            raise IndexError(idx)

        event_idx = int(
            np.searchsorted(
                self.cumulative_counts,
                idx,
                side="right",
            )
        )

        previous_count = (
            int(self.cumulative_counts[event_idx - 1])
            if event_idx > 0
            else 0
        )

        local_window_idx = idx - previous_count

        start = local_window_idx * self.n_channels
        end = start + self.n_channels

        signal = self.events[event_idx]

        window = signal.iloc[start:end].to_numpy(
            dtype=np.float32,
            copy=True,
        )

        if window.shape != (self.n_channels, self.window_size):
            raise ValueError(
                f"Invalid window shape: {window.shape}."
            )

        if not np.isfinite(window).all():
            raise ValueError(
                f"Window {idx} contains NaN or infinite values."
            )

        return torch.from_numpy(
            np.ascontiguousarray(window)
        )


class MOMENTTrainer:
    """
    Self-supervised MOMENT trainer for ThreeWToolkit datasets.

    Supports reconstruction using masked time-series modeling.
    """

    MODEL_REPOSITORIES = {
        "small": "AutonLab/MOMENT-1-small",
        "base": "AutonLab/MOMENT-1-base",
        "large": "AutonLab/MOMENT-1-large",
    }

    def __init__(
        self,
        model_size: str = "small",
        window_size: int = 128,
        batch_size: int = 32,
        epochs: int = 50,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        mask_ratio: float = 0.3,
        head_dropout: float = 0.1,
        optimizer_name: str = "AdamW",
        optimizer_kwargs: Optional[dict] = None,
        scheduler_name: Optional[str] = None,
        scheduler_kwargs: Optional[dict] = None,
        freeze_embedder: bool = False,
        freeze_encoder: bool = False,
        freeze_head: bool = False,
        num_workers: int = 0,
        gradient_clip: Optional[float] = 1.0,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        if model_size not in self.MODEL_REPOSITORIES:
            raise ValueError(
                f"Invalid model_size: {model_size}. "
                f"Choose from {list(self.MODEL_REPOSITORIES)}."
            )

        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be between 0 and 1.")

        if window_size <= 0 or batch_size <= 0 or epochs <= 0:
            raise ValueError(
                "window_size, batch_size and epochs must be positive."
            )

        self.model_size = model_size
        self.model_name = self.MODEL_REPOSITORIES[model_size]

        self.window_size = window_size
        self.batch_size = batch_size
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.mask_ratio = mask_ratio
        self.head_dropout = head_dropout

        self.optimizer_name = optimizer_name
        self.optimizer_kwargs = optimizer_kwargs or {}

        self.scheduler_name = scheduler_name
        self.scheduler_kwargs = scheduler_kwargs or {}

        self.freeze_embedder = freeze_embedder
        self.freeze_encoder = freeze_encoder
        self.freeze_head = freeze_head

        self.num_workers = num_workers
        self.gradient_clip = gradient_clip

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.seed = seed
        self.history = []

        self.model = None
        self.optimizer = None
        self.scheduler = None

        self.n_channels = None
        self.variables = None

        self._set_seed(seed)
        self._initialize_model()

    # ---------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------

    @staticmethod
    def _set_seed(seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _initialize_model(self):
        model_kwargs = {
            "task_name": "reconstruction",
            "seq_len": self.window_size,
            "mask_ratio": self.mask_ratio,
            "freeze_embedder": self.freeze_embedder,
            "freeze_encoder": self.freeze_encoder,
            "freeze_head": self.freeze_head,
            "head_dropout": self.head_dropout,
        }

        self.model = MOMENTPipeline.from_pretrained(
            self.model_name,
            model_kwargs=model_kwargs,
        )

        self.model.init()
        self.model.to(self.device)

        trainable_parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad
        ]

        if not trainable_parameters:
            raise ValueError(
                "The model has no trainable parameters. "
                "Check the freeze_* configuration."
            )

        optimizer_class = getattr(
            torch.optim,
            self.optimizer_name,
            None,
        )

        if optimizer_class is None:
            raise ValueError(
                f"Unknown optimizer: {self.optimizer_name}"
            )

        optimizer_params = {
            "lr": self.learning_rate,
            "weight_decay": self.weight_decay,
            **self.optimizer_kwargs,
        }

        self.optimizer = optimizer_class(
            trainable_parameters,
            **optimizer_params,
        )

        if self.scheduler_name is not None:
            scheduler_class = getattr(
                torch.optim.lr_scheduler,
                self.scheduler_name,
                None,
            )

            if scheduler_class is None:
                raise ValueError(
                    f"Unknown scheduler: {self.scheduler_name}"
                )

            self.scheduler = scheduler_class(
                self.optimizer,
                **self.scheduler_kwargs,
            )

    # ---------------------------------------------------------
    # Data preparation
    # ---------------------------------------------------------

    def _prepare_data(self, dataset):
        """
        Convert ThreeWToolkit DatasetOutputs into a PyTorch Dataset.
        """

        adapted_dataset = _ToolkitWindowDataset(
            dataset=dataset,
            window_size=self.window_size,
        )

        if self.n_channels is None:
            self.n_channels = adapted_dataset.n_channels
            self.variables = adapted_dataset.variables

        elif adapted_dataset.n_channels != self.n_channels:
            raise ValueError(
                "Training and validation datasets have "
                "different channel counts."
            )

        elif adapted_dataset.variables != self.variables:
            raise ValueError(
                "Training and validation datasets have "
                "different variable ordering."
            )

        return adapted_dataset

    def _create_dataloader(self, dataset, shuffle: bool):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
            drop_last=False,
        )

    # ---------------------------------------------------------
    # Loss
    # ---------------------------------------------------------

    @staticmethod
    def _reconstruction_loss(outputs, target):
        """
        MSE over masked and valid time positions only.

        MOMENT mask convention:
            1 = observed
            0 = masked

        The mask is shared across channels.
        """

        reconstruction = outputs.reconstruction
        pretrain_mask = outputs.pretrain_mask
        input_mask = outputs.input_mask

        masked_positions = (
            (1.0 - pretrain_mask) * input_mask
        )

        masked_positions = masked_positions.unsqueeze(1)

        squared_error = (
            reconstruction - target
        ).pow(2)

        weighted_error = squared_error * masked_positions

        denominator = (
            masked_positions.sum() * target.shape[1]
        )

        if denominator.item() == 0:
            raise RuntimeError(
                "No masked valid positions found. "
                "Check mask_ratio and input_mask."
            )

        return weighted_error.sum() / denominator

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format a duration as HH:MM:SS."""
        total_seconds = int(seconds)
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    # ---------------------------------------------------------
    # Training and validation
    # ---------------------------------------------------------

    def _run_epoch(
        self,
        dataloader,
        training: bool,
        epoch: int,
    ):
        self.model.train(training)

        total_loss = 0.0
        total_samples = 0

        phase = "Train" if training else "Validation"
        progress = tqdm(
            dataloader,
            desc=f"{phase} | Epoch {epoch}/{self.epochs}",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
        )

        context = torch.enable_grad() if training else torch.no_grad()

        with context:
            for batch in progress:
                batch = batch.to(
                    self.device,
                    dtype=torch.float32,
                    non_blocking=True,
                )

                input_mask = torch.ones(
                    batch.shape[0],
                    batch.shape[-1],
                    device=self.device,
                )

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                outputs = self.model(
                    x_enc=batch,
                    input_mask=input_mask,
                )

                loss = self._reconstruction_loss(
                    outputs,
                    batch,
                )

                if training:
                    loss.backward()

                    if self.gradient_clip is not None:
                        nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.gradient_clip,
                        )

                    self.optimizer.step()

                batch_size = batch.shape[0]
                total_loss += loss.item() * batch_size
                total_samples += batch_size

                progress.set_postfix(
                    loss=f"{total_loss / total_samples:.6f}"
                )

        if total_samples == 0:
            raise RuntimeError("The dataloader produced no samples.")

        return total_loss / total_samples

    def fit(
        self,
        train_dataset,
        val_dataset=None,
        save_best_to: Optional[str] = None,
    ):
        """
        Train MOMENT using ThreeWToolkit DatasetOutputs.
        """

        print("[FIT] Preparando dataset de treinamento...", flush=True) #debug
        train_data = self._prepare_data(train_dataset)

        print(
            f"[FIT] Treinamento preparado: "
            f"{len(train_data):,} janelas.",
            flush=True,
        )

        train_loader = self._create_dataloader(
            train_data,
            shuffle=True,
        )

        val_loader = None

        if val_dataset is not None:
            print("[FIT] Preparando dataset de validação...", flush=True)
            val_data = self._prepare_data(val_dataset)

            print(
                f"[FIT] Validação preparada: "
                f"{len(val_data):,} janelas.",
                flush=True,
            )

            val_loader = self._create_dataloader(
                val_data,
                shuffle=False,
            )

        print("[FIT] Iniciando treinamento...", flush=True)

        best_val_loss = float("inf")
        training_start = perf_counter()

        for epoch in range(1, self.epochs + 1):
            epoch_start = perf_counter()

            train_loss = self._run_epoch(
                train_loader,
                training=True,
                epoch=epoch,
            )

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
            }

            if val_loader is not None:
                val_loss = self._run_epoch(
                    val_loader,
                    training=False,
                    epoch=epoch,
                )

                metrics["val_loss"] = val_loss

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

                    if save_best_to is not None:
                        self.save_model(
                            save_best_to,
                            epoch=epoch,
                            metrics=metrics,
                        )

            elif save_best_to is not None:
                self.save_model(
                    save_best_to,
                    epoch=epoch,
                    metrics=metrics,
                )

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    monitored_loss = (
                        metrics["val_loss"]
                        if "val_loss" in metrics
                        else train_loss
                    )
                    self.scheduler.step(monitored_loss)
                else:
                    self.scheduler.step()

            metrics["learning_rate"] = (
                self.optimizer.param_groups[0]["lr"]
            )

            epoch_time = perf_counter() - epoch_start
            elapsed_time = perf_counter() - training_start

            metrics["epoch_time"] = epoch_time
            metrics["elapsed_time"] = elapsed_time

            self.history.append(metrics)

            val_message = (
                f" | val_loss: {metrics['val_loss']:.6f}"
                if "val_loss" in metrics
                else ""
            )

            print(
                f"Epoch [{epoch}/{self.epochs}] "
                f"| train_loss: {train_loss:.6f}"
                f"{val_message}"
                f" | lr: {metrics['learning_rate']:.2e}"
                f" | epoch_time: {self._format_time(epoch_time)}"
                f" | elapsed: {self._format_time(elapsed_time)}",
                flush=True,
            )

        total_time = perf_counter() - training_start
        print(
            f"[FIT] Treinamento concluído em "
            f"{self._format_time(total_time)}.",
            flush=True,
        )

        return self.history

    # ---------------------------------------------------------
    # Saving and loading
    # ---------------------------------------------------------

    def _get_config(self):
        return {
            "model_size": self.model_size,
            "model_name": self.model_name,
            "window_size": self.window_size,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "mask_ratio": self.mask_ratio,
            "freeze_embedder": self.freeze_embedder,
            "freeze_encoder": self.freeze_encoder,
            "freeze_head": self.freeze_head,
            "n_channels": self.n_channels,
            "variables": self.variables,
        }

    def save_model(
        self,
        path: str,
        epoch: Optional[int] = None,
        metrics: Optional[dict] = None,
    ):
        """
        Save model weights and training metadata.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "config": self._get_config(),
                "epoch": epoch,
                "metrics": metrics,
                "history": self.history,
            },
            path,
        )

        print(f"Model saved to: {path}")

    def save_checkpoint(self, path: str):
        """
        Save a resumable training checkpoint.
        """

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": (
                self.scheduler.state_dict()
                if self.scheduler is not None
                else None
            ),
            "config": self._get_config(),
            "history": self.history,
        }

        torch.save(checkpoint, path)
        print(f"Checkpoint saved to: {path}")

    def load_checkpoint(self, path: str):
        """
        Restore model, optimizer, scheduler and training history.
        """

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if (
            self.scheduler is not None
            and checkpoint["scheduler_state_dict"] is not None
        ):
            self.scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        self.history = checkpoint.get("history", [])

        print(f"Checkpoint loaded from: {path}")

    def load_model_weights(self, path: str):
        """
        Load only model weights from a saved model file.
        """

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print(f"Model weights loaded from: {path}")
