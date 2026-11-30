
from typing import Literal

import numpy as np
import pandas as pd

from ThreeWToolkit.dataset import ParquetDataset
from ThreeWToolkit.core.dataset_outputs import DatasetOutputs
from ThreeWToolkit.core.base_clustering import ResamplingConfig
from ThreeWToolkit.clustering import TimeSeriesResampler


class ResampledParquetDataset(ParquetDataset):
    """
    Lazy ParquetDataset wrapper that resamples each event when loaded.

    The original dataset files are never modified.
    """

    def __init__(
        self,
        dataset: ParquetDataset,
        step_size: int = 60,
        step_method: Literal["slice", "mean"] = "slice",
    ):
        if step_size < 1:
            raise ValueError("step_size must be >= 1")

        # Reuse the original dataset structure without reloading it.
        self.config = dataset.config
        self.files_events = dataset.files_events

        self._source_dataset = dataset

        self.resampling_config = ResamplingConfig(
            step_size=step_size,
            step_method=step_method,
        )

        self.resampler = TimeSeriesResampler(
            self.resampling_config
        )

    def load_file(self, idx: int) -> DatasetOutputs:
        """
        Load an event and resample its signals.
        """

        # Load the original event using the Toolkit implementation.
        event = self._source_dataset.load_file(idx)

        signal = event.signal

        if signal.empty:
            return event

        # Extract each column as an independent time series.
        columns = signal.columns

        series = [
            signal[column].to_numpy(dtype=np.float64)
            for column in columns
        ]

        # Apply the ThreeWToolkit resampler.
        resampled_series = self.resampler.transform(series)

        # Determine the timestamps corresponding to the samples.
        step = self.resampling_config.step_size

        if self.resampling_config.step_method == "slice":
            new_index = signal.index[::step]

        else:
            truncated_length = (
                len(signal) // step
            ) * step

            new_index = signal.index[:truncated_length:step]

        # Reconstruct the DataFrame.
        resampled_signal = pd.DataFrame(
            {
                column: values
                for column, values in zip(columns, resampled_series)
            },
            index=new_index,
        )

        resampled_signal.attrs = signal.attrs.copy()

        # Align labels to the selected timestamps.
        if event.label is not None:
            resampled_label = event.label.reindex(new_index)
        else:
            resampled_label = None

        return DatasetOutputs(
            signal=resampled_signal,
            label=resampled_label,
            metadata=event.metadata.copy(),
        )
