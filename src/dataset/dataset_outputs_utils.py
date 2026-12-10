
import pandas as pd

from ThreeWToolkit.core.dataset_outputs import DatasetOutputs


def _separate_class(data: DatasetOutputs) -> tuple[DatasetOutputs, DatasetOutputs]:
    """
    Separate the temporal 'class' column from signal data.

    Returns:
        signals: DatasetOutputs containing all signal columns except 'class'.
        classes: DatasetOutputs containing only the 'class' column.
    """

    if "class" not in data.signal.columns:
        raise ValueError("The input DatasetOutputs has no 'class' column.")

    signals = DatasetOutputs(
        signal=data.signal.drop(columns=["class"]).copy(),
        label=data.label.copy() if data.label is not None else None,
        metadata=data.metadata.copy(),
    )

    classes = DatasetOutputs(
        signal=data.signal[["class"]].copy(),
        label=data.label.copy() if data.label is not None else None,
        metadata=data.metadata.copy(),
    )

    # Validate separation
    assert len(signals.signal) == len(data.signal)
    assert len(classes.signal) == len(data.signal)

    assert signals.signal.index.equals(data.signal.index)
    assert classes.signal.index.equals(data.signal.index)

    assert signals.signal.equals(data.signal.drop(columns=["class"]))
    assert classes.signal.equals(data.signal[["class"]])

    assert signals.label.equals(data.label) if data.label is not None else signals.label is None
    assert classes.label.equals(data.label) if data.label is not None else classes.label is None

    assert signals.metadata == data.metadata
    assert classes.metadata == data.metadata

    return signals, classes


def _merge_class(
    signals: DatasetOutputs,
    classes: DatasetOutputs,
) -> DatasetOutputs:
    """
    Merge signal data and temporal class into a single DatasetOutputs.

    Validates temporal alignment, metadata and labels before concatenation.
    """

    if list(classes.signal.columns) != ["class"]:
        raise ValueError(
            "The classes DatasetOutputs must contain exactly one column: 'class'."
        )

    # Validate row count
    if len(signals.signal) != len(classes.signal):
        raise ValueError(
            f"Different number of rows: signals={len(signals.signal)}, "
            f"classes={len(classes.signal)}."
        )

    # Validate temporal index
    if not signals.signal.index.equals(classes.signal.index):
        raise ValueError(
            "Signal and class indexes do not match. "
            "Cannot safely merge temporal data."
        )

    # Validate metadata
    if signals.metadata != classes.metadata:
        raise ValueError("Signal and class metadata do not match.")

    # Validate labels
    if signals.label is None and classes.label is not None:
        raise ValueError("Only the classes DatasetOutputs has a label.")

    if signals.label is not None and classes.label is None:
        raise ValueError("Only the signals DatasetOutputs has a label.")

    if signals.label is not None and not signals.label.equals(classes.label):
        raise ValueError("Signal and class labels do not match.")

    # Prevent duplicate class column
    if "class" in signals.signal.columns:
        raise ValueError("Signals already contain a 'class' column.")

    # Concatenate without changing temporal order
    merged_signal = pd.concat(
        [signals.signal, classes.signal],
        axis=1,
    )

    # Validate merged result
    if len(merged_signal) != len(signals.signal):
        raise RuntimeError("Unexpected row count after concatenation.")

    if not merged_signal.index.equals(signals.signal.index):
        raise RuntimeError("Index changed during concatenation.")

    if merged_signal.columns.tolist() != (
        signals.signal.columns.tolist() + ["class"]
    ):
        raise RuntimeError("Unexpected column order after concatenation.")

    return DatasetOutputs(
        signal=merged_signal,
        label=signals.label.copy() if signals.label is not None else None,
        metadata=signals.metadata.copy(),
    )

def separate_dataset_class(dataset):
    separated = [
        _separate_class(dataset[i])
        for i in range(len(dataset))
    ]

    signals = [item[0] for item in separated]
    classes = [item[1] for item in separated]

    return signals, classes

def merge_dataset_class(
    signals_dataset: list[DatasetOutputs],
    classes_dataset: list[DatasetOutputs],
) -> list[DatasetOutputs]:
    """
    Merge signal and class DatasetOutputs for all events.
    """

    if len(signals_dataset) != len(classes_dataset):
        raise ValueError(
            f"Different number of events: "
            f"signals={len(signals_dataset)}, "
            f"classes={len(classes_dataset)}."
        )

    merged_dataset = []

    for i, (signals, classes) in enumerate(
        zip(signals_dataset, classes_dataset)
    ):
        try:
            merged = _merge_class(signals, classes)
        except (ValueError, AssertionError) as e:
            raise ValueError(
                f"Failed to merge event {i}: {e}"
            ) from e

        merged_dataset.append(merged)

    return merged_dataset
