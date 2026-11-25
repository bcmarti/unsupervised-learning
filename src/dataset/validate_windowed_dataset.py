import numpy as np
import pandas as pd

def validate_windowed_dataset(
    dataset,
    window_size: int,
    expected_variables: list[str] | None = None,
):
    """Validate ThreeWToolkit windows for MOMENT compatibility."""

    print("\n" + "=" * 70)
    print("WINDOWED DATASET VALIDATION")
    print("=" * 70)

    if len(dataset) == 0:
        raise ValueError("Windowed dataset is empty.")

    expected_channels = (
        len(expected_variables)
        if expected_variables is not None
        else None
    )

    total_windows = 0
    reference_variables = None

    for event_idx in range(len(dataset)):
        event = dataset[event_idx]
        signal = event.signal

        if not isinstance(signal, pd.DataFrame):
            raise TypeError(
                f"Event {event_idx}: expected DataFrame, "
                f"got {type(signal).__name__}."
            )

        if not isinstance(signal.index, pd.MultiIndex):
            raise ValueError(
                f"Event {event_idx}: expected MultiIndex."
            )

        if signal.index.names != ["window", "variable"]:
            raise ValueError(
                f"Event {event_idx}: unexpected index levels "
                f"{signal.index.names}."
            )

        variables = (
            signal.index
            .get_level_values("variable")
            .unique()
            .tolist()
        )

        if reference_variables is None:
            reference_variables = variables

        elif variables != reference_variables:
            raise ValueError(
                f"Event {event_idx}: inconsistent variable order."
            )

        n_variables = len(variables)
        n_rows = len(signal)

        if n_rows % n_variables != 0:
            raise ValueError(
                f"Event {event_idx}: number of rows "
                f"({n_rows}) is not divisible by "
                f"number of variables ({n_variables})."
            )

        n_windows = n_rows // n_variables

        if signal.shape[1] != window_size:
            raise ValueError(
                f"Event {event_idx}: expected window size "
                f"{window_size}, got {signal.shape[1]}."
            )

        if expected_channels is not None:
            if n_variables != expected_channels:
                raise ValueError(
                    f"Event {event_idx}: expected "
                    f"{expected_channels} variables, "
                    f"got {n_variables}: {variables}"
                )

            if variables != expected_variables:
                raise ValueError(
                    f"Event {event_idx}: variable names/order "
                    f"do not match expected_variables."
                )

        # Validate window-variable ordering.
        window_ids = (
            signal.index
            .get_level_values("window")
            .unique()
        )

        for window_id in window_ids:
            window_variables = (
                signal.xs(window_id, level="window")
                .index
                .tolist()
            )

            if window_variables != variables:
                raise ValueError(
                    f"Event {event_idx}, window {window_id}: "
                    "inconsistent variable ordering."
                )

        # Convert to MOMENT format:
        # [number_of_windows, channels, sequence_length]
        X = signal.to_numpy(
            dtype=np.float32
        ).reshape(
            n_windows,
            n_variables,
            window_size,
        )

        if not np.isfinite(X).all():
            raise ValueError(
                f"Event {event_idx}: NaN or infinite values found."
            )

        total_windows += n_windows

        if event_idx == 0:
            print(f"First event: {event.metadata}")
            print(f"Variables: {variables}")
            print(f"Windows: {n_windows:,}")
            print(f"Channels: {n_variables}")
            print(f"Window size: {window_size}")
            print(f"Tensor shape: {X.shape}")

    print("\nValidation summary:")
    print(f"Events: {len(dataset):,}")
    print(f"Total windows: {total_windows:,}")
    print(f"Channels: {len(reference_variables)}")
    print(f"Sequence length: {window_size}")
    print(
        f"MOMENT input: "
        f"[batch_size, {len(reference_variables)}, {window_size}]"
    )

    print("\n[OK] All events validated.")
    print("[OK] All windows have consistent dimensions.")
    print("[OK] All signals contain finite values.")

    print("=" * 70)