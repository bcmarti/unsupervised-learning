from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from matplotlib.colors import to_rgb, to_hex
from matplotlib.patches import Patch

from histogram import VectorHistograms


class MOMENTReconstructionEvaluator:
    """Evaluate MOMENT reconstruction at window and event levels."""

    CLASS_GROUPS = {
        "normal": [0],
        "anomaly": list(range(1, 10)),
        "transient": list(range(101, 110)),
        "failure": list(range(1, 10)) + list(range(101, 110)),
    }

    def __init__(
        self,
        trainer,
        window_size: int,
        overlap: float = 0.0,
        pad_start: bool = False,
        batch_size: int = 32,
    ):
        self.trainer = trainer
        self.model = trainer.model
        self.device = trainer.device
        self.variables = list(trainer.variables)

        self.window_size = window_size
        self.overlap = overlap
        self.pad_start = pad_start
        self.batch_size = batch_size

        self.step = max(
            int(window_size * (1 - overlap)),
            1,
        )

        self.padding_start = window_size - 1 if pad_start else 0

        if "class" in self.variables:
            raise ValueError("'class' must not be a MOMENT input channel.")

        if not self.variables:
            raise ValueError("No model input variables found.")

        if window_size <= 0:
            raise ValueError("window_size must be positive.")

        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1).")

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

    # ---------------------------------------------------------
    # Dataset extraction
    # ---------------------------------------------------------

    def _extract_windows(self, dataset):
        windows = []
        discarded_empty_class_windows = 0

        for event_idx, event in enumerate(dataset):
            signal = event.signal

            if not isinstance(signal.index, pd.MultiIndex):
                raise ValueError(
                    f"Event {event_idx}: expected MultiIndex."
                )

            if list(signal.index.names) != ["window", "variable"]:
                raise ValueError(
                    f"Event {event_idx}: invalid index structure."
                )

            available_variables = (
                signal.index
                .get_level_values("variable")
                .unique()
                .tolist()
            )

            if "class" not in available_variables:
                raise ValueError(
                    f"Event {event_idx}: missing temporal class."
                )

            sensor_variables = [
                variable
                for variable in available_variables
                if variable != "class"
            ]

            if sensor_variables != self.variables:
                raise ValueError(
                    f"Event {event_idx}: variable mismatch.\n"
                    f"Expected: {self.variables}\n"
                    f"Received: {sensor_variables}"
                )

            window_ids = (
                signal.index
                .get_level_values("window")
                .unique()
                .tolist()
            )

            for window_id in window_ids:
                window = signal.xs(
                    window_id,
                    level="window",
                )

                x = window.loc[self.variables].to_numpy(
                    dtype=np.float32
                )

                # Convert empty, non-numeric, NaN, and infinite labels
                # into values that can be detected and rejected.
                labels = pd.to_numeric(
                    window.loc["class"],
                    errors="coerce",
                ).to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )

                if x.shape != (
                    len(self.variables),
                    self.window_size,
                ):
                    raise ValueError(
                        f"Event {event_idx}, window {window_id}: "
                        f"invalid window shape {x.shape}; expected "
                        f"({len(self.variables)}, {self.window_size})."
                    )

                if not np.isfinite(x).all():
                    raise ValueError(
                        f"Event {event_idx}, window {window_id}: "
                        "non-finite input values."
                    )

                if len(labels) != self.window_size:
                    raise ValueError(
                        f"Event {event_idx}, window {window_id}: "
                        "invalid temporal class length."
                    )

                # Discard the entire window if ANY timestep has an
                # empty, non-numeric, NaN, or infinite class label.
                if not np.isfinite(labels).all():
                    discarded_empty_class_windows += 1
                    continue

                windows.append({
                    "event_idx": event_idx,
                    "window_id": int(window_id),
                    "metadata": event.metadata.copy(),
                    "x": x,
                    "labels": labels,
                    "start": (
                        int(window_id) * self.step
                        - self.padding_start
                    ),
                })

        print(
            "[EXTRACTION] Discarded "
            f"{discarded_empty_class_windows} windows "
            "with missing or invalid class labels."
        )

        if not windows:
            raise ValueError(
                "No valid windows remain after class-label validation."
            )

        return windows

    # ---------------------------------------------------------
    # Inference
    # ---------------------------------------------------------

    def _predict(self, windows):
        self.model.eval()

        predictions = []
        masks = []

        with torch.no_grad():
            for start in range(0, len(windows), self.batch_size):
                batch_windows = windows[
                    start:start + self.batch_size
                ]

                batch = np.stack([
                    item["x"] for item in batch_windows
                ])

                batch = torch.from_numpy(
                    np.ascontiguousarray(batch)
                ).to(
                    self.device,
                    dtype=torch.float32,
                )

                input_mask = torch.ones(
                    batch.shape[0],
                    batch.shape[-1],
                    device=self.device,
                )

                outputs = self.model(
                    x_enc=batch,
                    input_mask=input_mask,
                )

                reconstruction = (
                    outputs.reconstruction
                    .detach()
                    .cpu()
                    .numpy()
                )

                pretrain_mask = (
                    outputs.pretrain_mask
                    .detach()
                    .cpu()
                    .numpy()
                )

                if reconstruction.shape != batch.shape:
                    raise ValueError(
                        "Unexpected reconstruction shape: "
                        f"{reconstruction.shape}"
                    )

                pretrain_mask = np.squeeze(pretrain_mask)

                if pretrain_mask.ndim == 1:
                    pretrain_mask = pretrain_mask[None, :]

                if pretrain_mask.shape != (
                    batch.shape[0],
                    self.window_size,
                ):
                    raise ValueError(
                        "Unexpected pretrain_mask shape: "
                        f"{pretrain_mask.shape}"
                    )

                # MOMENT convention: 1 = observed, 0 = masked.
                masked = pretrain_mask < 0.5

                predictions.extend(reconstruction)
                masks.extend(masked)

        for item, prediction, mask in zip(
            windows, predictions, masks
        ):
            item["prediction"] = prediction
            item["masked"] = mask

        return windows

    # ---------------------------------------------------------
    # Overlap aggregation (event-level evaluation)
    # ---------------------------------------------------------

    def _aggregate_events(self, windows):
        grouped = {}

        for item in windows:
            grouped.setdefault(
                item["event_idx"], []
            ).append(item)

        aggregated = {}

        for event_idx, event_windows in grouped.items():
            pred_sum = {}
            pred_count = {}
            real_sum = {}
            real_count = {}
            label_map = {}

            for item in event_windows:
                for t in range(self.window_size):
                    original_idx = item["start"] + t

                    # Ignore artificial left padding.
                    if original_idx < 0:
                        continue

                    label = item["labels"][t]

                    if original_idx in label_map:
                        previous = label_map[original_idx]

                        if label != previous:
                            raise ValueError(
                                "Inconsistent class labels "
                                f"at event {event_idx}, "
                                f"index {original_idx}: "
                                f"{previous} vs {label}."
                            )
                    else:
                        label_map[original_idx] = label

                    real = item["x"][:, t]

                    if original_idx not in real_sum:
                        real_sum[original_idx] = real.astype(
                            np.float64
                        )
                        real_count[original_idx] = 1
                    else:
                        real_sum[original_idx] += real
                        real_count[original_idx] += 1

                    # Aggregate only predictions at masked positions.
                    if item["masked"][t]:
                        prediction = item["prediction"][:, t]

                        if original_idx not in pred_sum:
                            pred_sum[original_idx] = (
                                prediction.astype(np.float64)
                            )
                            pred_count[original_idx] = 1
                        else:
                            pred_sum[original_idx] += prediction
                            pred_count[original_idx] += 1

            # An event may have no masked positions.
            indices = sorted(pred_sum)

            if not indices:
                continue

            real = np.stack([
                real_sum[i] / real_count[i]
                for i in indices
            ])

            prediction = np.stack([
                pred_sum[i] / pred_count[i]
                for i in indices
            ])

            labels = np.asarray([
                label_map[i] for i in indices
            ])

            aggregated[event_idx] = {
                "indices": np.asarray(indices),
                "real": real,
                "prediction": prediction,
                "labels": labels,
                "metadata": event_windows[0]["metadata"],
            }

        if not aggregated:
            raise ValueError(
                "No event timesteps received masked reconstruction predictions."
            )

        return aggregated

    # ---------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------

    @staticmethod
    def _calculate_metrics(real, prediction):
        if len(real) == 0:
            return {
                "n_timesteps": 0,
                "n_values": 0,
                "mse": np.nan,
                "rmse": np.nan,
                "mae": np.nan,
                "max_absolute_error": np.nan,
                "bias": np.nan,
            }

        residual = real - prediction
        absolute = np.abs(residual)
        mse = np.mean(residual ** 2)

        return {
            "n_timesteps": len(real),
            "n_values": residual.size,
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
            "mae": float(np.mean(absolute)),
            "max_absolute_error": float(np.max(absolute)),
            "bias": float(np.mean(residual)),
        }

    def _calculate_all_metrics(self, windows, aggregated):
        """
        Calculate six evaluation groups:

        Window level:
          - window_normal: only windows entirely labeled class 0.
          - window_failure: only windows entirely labeled with failure classes.

        Event level:
          - event_normal: aggregated timesteps labeled class 0.
          - event_transient: aggregated timesteps labeled 101–109.
          - event_anomaly: aggregated timesteps labeled 1–9.
          - event_failure: aggregated timesteps labeled 1–9 or 101–109.
        """

        window_groups = {
            "window_normal": [0],
            "window_failure": self.CLASS_GROUPS["failure"],
        }

        event_groups = {
            "event_normal": [0],
            "event_transient": self.CLASS_GROUPS["transient"],
            "event_anomaly": self.CLASS_GROUPS["anomaly"],
            "event_failure": self.CLASS_GROUPS["failure"],
        }

        rows = []

        # -----------------------------------------------------
        # Window-level metrics
        # Each eligible window contributes independently.
        # Overlapping windows are intentionally not aggregated.
        # -----------------------------------------------------

        for group_name, class_ids in window_groups.items():
            real_parts = []
            prediction_parts = []

            for item in windows:
                labels = item["labels"]

                # Require every timestep in the window to belong
                # to the target group.
                if not np.all(np.isin(labels, class_ids)):
                    continue

                valid = (
                    np.isin(labels, class_ids)
                    & item["masked"]
                )

                if not valid.any():
                    continue

                real_parts.append(item["x"][:, valid].T)
                prediction_parts.append(
                    item["prediction"][:, valid].T
                )

            if real_parts:
                real = np.concatenate(real_parts, axis=0)
                prediction = np.concatenate(
                    prediction_parts,
                    axis=0,
                )
            else:
                real = np.empty((0, len(self.variables)))
                prediction = real.copy()

            metrics = self._calculate_metrics(real, prediction)

            rows.append({
                "group": group_name,
                **metrics,
            })

        # -----------------------------------------------------
        # Event-level metrics
        # Each original event timestep is represented once after
        # overlap aggregation.
        # -----------------------------------------------------

        for group_name, class_ids in event_groups.items():
            real_parts = []
            prediction_parts = []

            for event in aggregated.values():
                labels = event["labels"]

                valid = (
                    np.isfinite(labels)
                    & np.isin(labels, class_ids)
                )

                if not valid.any():
                    continue

                real_parts.append(event["real"][valid])
                prediction_parts.append(
                    event["prediction"][valid]
                )

            if real_parts:
                real = np.concatenate(real_parts, axis=0)
                prediction = np.concatenate(
                    prediction_parts,
                    axis=0,
                )
            else:
                real = np.empty((0, len(self.variables)))
                prediction = real.copy()

            metrics = self._calculate_metrics(real, prediction)

            rows.append({
                "group": group_name,
                **metrics,
            })

        return pd.DataFrame(rows).set_index("group")

    # ---------------------------------------------------------
    # Window ranking
    # ---------------------------------------------------------

    def _rank_windows(self, windows):
        """
        Select best/worst homogeneous windows.

        Normal windows must contain only class 0.
        Failure windows must contain only classes 1–9 and 101–109.
        """

        categories = {
            "normal": [0],
            "failure": self.CLASS_GROUPS["failure"],
        }

        selected = {}

        for category, class_ids in categories.items():
            candidates = []

            for item in windows:
                labels = item["labels"]

                # All labels in the window must belong to the
                # requested category. Mixed windows are rejected.
                if not np.all(np.isin(labels, class_ids)):
                    continue

                valid = (
                    np.isin(labels, class_ids)
                    & item["masked"]
                )

                if not valid.any():
                    continue

                real = item["x"][:, valid].T
                prediction = item["prediction"][:, valid].T

                mse = np.mean((real - prediction) ** 2)
                candidates.append((mse, item))

            if candidates:
                selected[category] = {
                    "best": min(
                        candidates, key=lambda x: x[0]
                    )[1],
                    "worst": max(
                        candidates, key=lambda x: x[0]
                    )[1],
                }

                print(
                    f"[RANKING] {category}: "
                    f"{len(candidates)} homogeneous windows evaluated."
                )
            else:
                print(
                    f"[RANKING] No homogeneous windows found "
                    f"for '{category}'."
                )

        return selected

    # ---------------------------------------------------------
    # Reconstruction plots
    # ---------------------------------------------------------

    def _plot_selected_windows(self, selected_windows, output_dir):
        """Save one plot per signal, with class intervals in the background."""

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Soft colors for anomaly classes 1–9.
        anomaly_colors = {
            1: "#C98F91",
            2: "#D5A878",
            3: "#A9B9D6",
            4: "#B7A4CA",
            5: "#91B8AD",
            6: "#C5B17F",
            7: "#A6B99A",
            8: "#C49DB4",
            9: "#9FB9C8",
        }

        def lighten_color(color, amount=0.45):
            rgb = np.array(to_rgb(color))
            return to_hex(rgb + (1.0 - rgb) * amount)

        class_colors = {0: "#B8D8CE"}

        for class_id, color in anomaly_colors.items():
            class_colors[class_id] = color
            class_colors[class_id + 100] = lighten_color(color)

        for category, selections in selected_windows.items():
            if selections is None:
                continue

            # Support a flat selection as well as the nested
            # {"best": item, "worst": item} structure.
            if "x" in selections:
                selections = {"selected": selections}

            for selection_name, item in selections.items():
                if item is None:
                    continue

                real = item["x"]
                prediction = item["prediction"]
                masked = item["masked"]
                labels = np.asarray(item["labels"]).reshape(-1)

                n_channels, window_size = real.shape

                if prediction.shape != real.shape:
                    raise ValueError(
                        f"Shape mismatch for '{category}/{selection_name}': "
                        f"real={real.shape}, prediction={prediction.shape}."
                    )

                if masked.shape != (window_size,):
                    raise ValueError(
                        f"Invalid mask shape: expected ({window_size},), "
                        f"got {masked.shape}."
                    )

                if labels.shape != (window_size,):
                    raise ValueError(
                        f"Invalid labels shape: expected ({window_size},), "
                        f"got {labels.shape}."
                    )

                # Hide predictions at non-masked positions.
                prediction_plot = prediction.copy()
                prediction_plot[:, ~masked] = np.nan

                present_classes = sorted({
                    int(label)
                    for label in labels
                    if np.isfinite(label)
                    and int(label) in class_colors
                })

                class_handles = []

                for class_id in present_classes:
                    if class_id == 0:
                        class_name = "Normal"
                    elif 1 <= class_id <= 9:
                        class_name = "Anomaly"
                    else:
                        class_name = "Transient"

                    class_handles.append(
                        Patch(
                            facecolor=class_colors[class_id],
                            edgecolor="none",
                            label=f"Class {class_id} — {class_name}",
                        )
                    )

                # One independent image per sensor variable.
                for channel_idx in range(n_channels):
                    fig, ax = plt.subplots(figsize=(16, 5))

                    # Highlight contiguous intervals of each class.
                    start = 0

                    for timestep in range(1, window_size + 1):
                        previous_class = int(labels[timestep - 1])

                        current_class = (
                            int(labels[timestep])
                            if timestep < window_size
                            else None
                        )

                        if current_class != previous_class:
                            if previous_class in class_colors:
                                ax.axvspan(
                                    start - 0.5,
                                    timestep - 0.5,
                                    color=class_colors[previous_class],
                                    alpha=0.35,
                                    linewidth=0,
                                    zorder=0,
                                )

                            start = timestep

                    ax.plot(
                        real[channel_idx],
                        label="Real",
                        color="tab:blue",
                        linewidth=1.5,
                        zorder=3,
                    )

                    ax.plot(
                        prediction_plot[channel_idx],
                        label="Reconstructed (masked positions)",
                        color="tab:orange",
                        linewidth=1.5,
                        zorder=4,
                    )

                    variable_name = str(self.variables[channel_idx])

                    ax.set_title(variable_name, fontsize=12)
                    ax.set_xlabel("Timestep")
                    ax.set_ylabel("Value")

                    ax.grid(
                        True,
                        linestyle="--",
                        alpha=0.3,
                        zorder=2,
                    )

                    ax.legend(loc="upper right")

                    if class_handles:
                        fig.legend(
                            handles=class_handles,
                            loc="upper center",
                            bbox_to_anchor=(0.5, 0.98),
                            ncol=min(5, len(class_handles)),
                            frameon=False,
                            fontsize=9,
                        )

                    fig.suptitle(
                        f"{category.title()} — "
                        f"{selection_name.title()} Reconstruction",
                        fontsize=14,
                        y=1.08,
                    )

                    fig.tight_layout(rect=[0, 0, 1, 0.88])

                    safe_variable_name = (
                        variable_name
                        .replace("/", "_")
                        .replace(" ", "_")
                    )

                    output_path = output_dir / (
                        f"{category}_{selection_name}_"
                        f"{safe_variable_name}.png"
                    )

                    fig.savefig(
                        output_path,
                        dpi=150,
                        bbox_inches="tight",
                    )

                    plt.close(fig)

                    print(
                        f"Saved reconstruction plot: {output_path}"
                    )

    # ---------------------------------------------------------
    # Event-level vector residual histograms
    # ---------------------------------------------------------

    def _plot_vector_histograms(self, windows, events, output_dir):
        """Generate window-level and event-level vector residual histograms."""

        BINS = 100
        FIGSIZE = (12, 6)
        FONT_SIZE = 18

        X_PERCENTILE = 100
        X_RANGE = None

        NORMALIZE_VECTORS = False
        NORMALIZE_HISTOGRAM = True
        LOG_SCALE = False

        output_dir = Path(output_dir) / "vector_histograms"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Each level has its own groups and its own shared axis ranges.
        # Window histograms use every homogeneous eligible window.
        window_groups = {
            "window_normal": [0],
            "window_failure": self.CLASS_GROUPS["failure"],
        }

        event_groups = {
            "event_normal": [0],
            "event_transient": self.CLASS_GROUPS["transient"],
            "event_anomaly": self.CLASS_GROUPS["anomaly"],
            "event_failure": self.CLASS_GROUPS["failure"],
        }

        analyzers = {
            "window": {},
            "event": {},
        }

        # -----------------------------------------------------
        # Window-level residual vectors
        # -----------------------------------------------------

        for group_name, class_ids in window_groups.items():
            real_parts = []
            prediction_parts = []

            for item in windows:
                labels = item["labels"]

                # Only homogeneous windows are eligible.
                if not np.all(np.isin(labels, class_ids)):
                    continue

                # Use only positions MOMENT masked for reconstruction.
                valid = (
                    np.isin(labels, class_ids)
                    & item["masked"]
                )

                if not valid.any():
                    continue

                real_parts.append(item["x"][:, valid].T)
                prediction_parts.append(
                    item["prediction"][:, valid].T
                )

            if not real_parts:
                print(
                    f"[HISTOGRAM] No eligible windows for "
                    f"'{group_name}'. Skipping."
                )
                continue

            real = np.concatenate(real_parts, axis=0)
            prediction = np.concatenate(
                prediction_parts,
                axis=0,
            )

            # VectorHistograms expects:
            # (n_windows, window_size, n_signals).
            # Each masked timestep is represented as a window of size 1.
            real = real[:, np.newaxis, :]
            prediction = prediction[:, np.newaxis, :]

            analyzers["window"][group_name] = VectorHistograms(
                ground_truth=real,
                prediction=prediction,
                signal_names=self.variables,
                normalize_vectors=NORMALIZE_VECTORS,
            )

        # -----------------------------------------------------
        # Event-level residual vectors
        # -----------------------------------------------------

        for group_name, class_ids in event_groups.items():
            real_parts = []
            prediction_parts = []

            # events is keyed by event_idx; iterate over event records.
            for event in events.values():
                labels = event["labels"]

                valid = (
                    np.isfinite(labels)
                    & np.isin(labels, class_ids)
                )

                if not valid.any():
                    continue

                real_parts.append(event["real"][valid])
                prediction_parts.append(
                    event["prediction"][valid]
                )

            if not real_parts:
                print(
                    f"[HISTOGRAM] No valid samples for "
                    f"'{group_name}'. Skipping."
                )
                continue

            real = np.concatenate(real_parts, axis=0)
            prediction = np.concatenate(
                prediction_parts,
                axis=0,
            )

            real = real[:, np.newaxis, :]
            prediction = prediction[:, np.newaxis, :]

            analyzers["event"][group_name] = VectorHistograms(
                ground_truth=real,
                prediction=prediction,
                signal_names=self.variables,
                normalize_vectors=NORMALIZE_VECTORS,
            )

        # -----------------------------------------------------
        # Compute independent shared X ranges for each level.
        # The two window histograms share one range; the four
        # event histograms share another range.
        # -----------------------------------------------------

        if X_RANGE is not None:
            configured_x_range = tuple(map(float, X_RANGE))

            if (
                configured_x_range[0] < 0
                or configured_x_range[1] <= configured_x_range[0]
            ):
                raise ValueError(
                    "X_RANGE must satisfy 0 <= min < max."
                )
        else:
            if not 0 < X_PERCENTILE <= 100:
                raise ValueError(
                    "X_PERCENTILE must be in (0, 100]."
                )
            configured_x_range = None

        shared_x_ranges = {}

        for level, level_analyzers in analyzers.items():
            if not level_analyzers:
                continue

            if configured_x_range is not None:
                shared_x_ranges[level] = configured_x_range
                continue

            shared_maximum = max(
                float(np.percentile(
                    analyzer.flat_distances,
                    X_PERCENTILE,
                ))
                for analyzer in level_analyzers.values()
            )

            if (
                not np.isfinite(shared_maximum)
                or shared_maximum <= 0
            ):
                shared_maximum = 1.0

            shared_x_ranges[level] = (0.0, shared_maximum)

        # Each level also shares its Y range internally.
        # Window and event Y ranges are independent.
        shared_y_ranges = {
            level: (0.0, 1.0)
            for level, level_analyzers in analyzers.items()
            if level_analyzers
        }

        # -----------------------------------------------------
        # Generate plots and statistics
        # -----------------------------------------------------

        for level, level_analyzers in analyzers.items():
            for group_name, analyzer in level_analyzers.items():
                histogram_path = output_dir / f"{group_name}.png"
                statistics_path = (
                    output_dir / f"{group_name}_statistics.csv"
                )

                analyzer.plot(
                    bins=BINS,
                    figsize=FIGSIZE,
                    show=False,
                    save_path=histogram_path,
                    log_scale=LOG_SCALE,
                    normalize_histogram=NORMALIZE_HISTOGRAM,
                    x_range=shared_x_ranges[level],
                    y_range=shared_y_ranges[level],
                    font_size=FONT_SIZE,
                    title=(
                        "Vector Residual Histogram — "
                        f"{group_name.replace('_', ' ').title()}"
                    ),
                )

                analyzer.statistics().to_csv(
                    statistics_path,
                    header=True,
                )

                print(f"Generated histogram: {histogram_path}")
                print(f"Generated statistics: {statistics_path}")

        for level, x_range in shared_x_ranges.items():
            print(
                f"[HISTOGRAM] Shared {level}-level X-axis range: "
                f"{x_range}"
            )

        for level, y_range in shared_y_ranges.items():
            print(
                f"[HISTOGRAM] Shared {level}-level Y-axis range: "
                f"{y_range}"
            )

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def evaluate(self, dataset, output_dir="evaluation"):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        print("[EVALUATION] Extracting windows...")
        windows = self._extract_windows(dataset)

        print(
            f"[EVALUATION] {len(windows):,} valid windows found."
        )

        print("[EVALUATION] Running reconstruction...")
        windows = self._predict(windows)

        print("[EVALUATION] Aggregating overlapping windows...")
        aggregated = self._aggregate_events(windows)

        print("[EVALUATION] Calculating window- and event-level metrics...")
        metrics = self._calculate_all_metrics(
            windows,
            aggregated,
        )

        metrics.to_csv(output_dir / "metrics.csv")

        print("[EVALUATION] Selecting homogeneous best/worst windows...")
        selected = self._rank_windows(windows)

        print("[EVALUATION] Generating reconstruction plots...")
        self._plot_selected_windows(
            selected,
            output_dir,
        )

        print("[EVALUATION] Generating event-level vector histograms...")
        self._plot_vector_histograms(
            windows,
            aggregated,
            output_dir,
        )

        print("[EVALUATION] Complete.")

        return {
            "metrics": metrics,
            "selected_windows": selected,
            "aggregated": aggregated,
            "windows": windows,
        }
