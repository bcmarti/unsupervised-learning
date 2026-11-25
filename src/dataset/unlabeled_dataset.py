from pathlib import Path
from typing import Any, Sequence
from pydantic import Field, field_validator
import pandas as pd

from ThreeWToolkit.core import DatasetOutputs, BaseDataset, BaseDatasetConfig


class UnlabeledParquetDatasetConfig(BaseDatasetConfig):
    """Configuration schema for loading an unlabeled Parquet dataset."""

    model_config = {"arbitrary_types_allowed": True}

    path: Path | str = Field(
        ...,
        description="Path to the directory containing Parquet files.",
    )

    columns: list[str] | None = Field(
        default=None,
        description="Specific signal columns to load. Loads all columns if None.",
    )

    recursive: bool = Field(
        default=True,
        description="Whether to search for Parquet files recursively.",
    )

    parquet_engine: str = Field(
        default="pyarrow",
        description="Parquet engine used to read the files.",
    )

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: Path | str) -> Path:
        """Convert the provided path to Path."""
        return Path(value) if isinstance(value, str) else value


class UnlabeledParquetDataset(BaseDataset):
    """
    Dataset handler for unlabeled Parquet files.

    Loads each Parquet file as an independent dataset instance.
    No target column or labels are required.
    """

    def __init__(self, config: UnlabeledParquetDatasetConfig):
        """
        Initialize the dataset.

        Args:
            config: Configuration for loading the dataset.
        """
        self.config = config
        self.root = Path(self.config.path)

        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.root}"
            )

        if not self.root.is_dir():
            raise NotADirectoryError(
                f"Dataset path is not a directory: {self.root}"
            )

        # Find all Parquet files
        pattern = "**/*.parquet" if self.config.recursive else "*.parquet"
        self.files_events = sorted(self.root.glob(pattern))

        if not self.files_events:
            raise FileNotFoundError(
                f"No Parquet files found in: {self.root}"
            )

    def __len__(self) -> int:
        """Return the number of Parquet files."""
        return len(self.files_events)

    def __getitem__(self, idx: int) -> DatasetOutputs:
        """Load and return one dataset instance."""
        return self.load_file(idx)

    def _relative_path(self, path: Path) -> Path:
        """Return a file path relative to the dataset root."""
        return path.relative_to(self.root)

    def load_file(self, idx: int) -> DatasetOutputs:
        """
        Load one Parquet file.

        Args:
            idx: Index of the file to load.

        Returns:
            DatasetOutputs containing signals, no labels, and metadata.
        """
        file_path = self.files_events[idx]
        relative_path = self._relative_path(file_path)

        parquet_file = pd.read_parquet(
            file_path,
            engine=self.config.parquet_engine,
        )

        # Select the requested signal columns
        if self.config.columns is not None:
            missing_columns = (
                set(self.config.columns) - set(parquet_file.columns)
            )

            if missing_columns:
                raise ValueError(
                    f"Columns not found in {relative_path}: "
                    f"{sorted(missing_columns)}"
                )

            signal_df = parquet_file[self.config.columns]
        else:
            signal_df = parquet_file

        return DatasetOutputs(
            signal=signal_df,
            label=None,
            metadata={
                "file_name": relative_path.name,
                "file_path": str(relative_path),
            },
        )

    def get_file_list(self) -> list[Path]:
        """Return the list of Parquet files relative to the dataset root."""
        return [
            self._relative_path(path)
            for path in self.files_events
        ]

    def schema_summary(self) -> pd.DataFrame:
        """
        Return a summary of the columns found in the dataset.

        The summary includes column names, data types, and the number
        of files in which each column is present.
        """
        schemas: dict[str, set[str]] = {}

        for file_path in self.files_events:
            parquet_file = pd.read_parquet(
                file_path,
                engine=self.config.parquet_engine,
            )

            for column, dtype in parquet_file.dtypes.items():
                schemas.setdefault(column, set()).add(str(dtype))

        return pd.DataFrame(
            [
                {
                    "column": column,
                    "dtype": ", ".join(sorted(dtypes)),
                    "n_files": sum(
                        column in pd.read_parquet(
                            file_path,
                            engine=self.config.parquet_engine,
                        ).columns
                        for file_path in self.files_events
                    ),
                }
                for column, dtypes in sorted(schemas.items())
            ]
        )

    def validate_files(self) -> list[dict[str, Any]]:
        """
        Validate the Parquet files and configured columns.

        Returns:
            A list containing validation errors. An empty list means
            all files passed validation.
        """
        errors = []

        for file_path in self.files_events:
            relative_path = self._relative_path(file_path)

            try:
                parquet_file = pd.read_parquet(
                    file_path,
                    engine=self.config.parquet_engine,
                )

                if self.config.columns is not None:
                    missing_columns = (
                        set(self.config.columns)
                        - set(parquet_file.columns)
                    )

                    if missing_columns:
                        errors.append(
                            {
                                "file": str(relative_path),
                                "error": (
                                    "Missing columns: "
                                    f"{sorted(missing_columns)}"
                                ),
                            }
                        )

            except Exception as exc:
                errors.append(
                    {
                        "file": str(relative_path),
                        "error": str(exc),
                    }
                )

        return errors

    def load_instances_by_variable(
        self,
        variables: Sequence[str] | None = None,
    ) -> dict[str, list[Any]]:
        """
        Load all instances grouped by signal variable.

        Args:
            variables: Variables to load. If None, uses the configured
                columns.

        Returns:
            Dictionary mapping each variable to its list of arrays.
        """
        target_variables = (
            list(variables)
            if variables is not None
            else (self.config.columns or [])
        )

        data_map: dict[str, list[Any]] = {
            variable: [] for variable in target_variables
        }

        for idx in range(len(self)):
            signal_df = self.load_file(idx).signal

            for variable in target_variables:
                if variable in signal_df.columns:
                    data_map[variable].append(
                        signal_df[variable].to_numpy()
                    )

        return data_map

    def describe(self) -> dict[str, Any]:
        """Return basic information about the dataset."""
        return {
            "path": str(self.root),
            "n_files": len(self),
            "recursive": self.config.recursive,
            "columns": self.config.columns,
            "parquet_engine": self.config.parquet_engine,
            "files": [
                str(self._relative_path(path))
                for path in self.files_events
            ],
        }
