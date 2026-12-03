
from pathlib import Path
from collections import defaultdict, deque
import shutil

import pandas as pd


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path("3W")

TABLES_DIR = Path("tables/threew_temporal_analysis")

OVERLAP_AUDIT = TABLES_DIR / "overlap_label_audit.csv"
OVERLAPS = TABLES_DIR / "overlaps.csv"

OUTPUT_DIR = BASE_DIR.parent / "3W_stitched"

TIMESTAMP_COL = "timestamp"

LABEL_COLUMNS = {"class", "state"}


# ============================================================
# Helpers
# ============================================================

def resolve_parquet(file_name: str) -> Path:
    path = BASE_DIR / file_name

    if not path.is_file():
        raise FileNotFoundError(
            f"Could not find Parquet file: {path}"
        )

    return path.resolve()



def read_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file and ensure timestamp is a regular column."""

    df = pd.read_parquet(path)

    # Normalize column names.
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # Handle timestamp stored as a DataFrame index.
    if TIMESTAMP_COL not in df.columns:

        index_names = list(df.index.names)

        if TIMESTAMP_COL in index_names:
            df = df.reset_index()

        # Also handle a DatetimeIndex without an explicit name.
        elif isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(
                columns={"index": TIMESTAMP_COL}
            )

        else:
            raise ValueError(
                f"Missing '{TIMESTAMP_COL}' column in {path}\n"
                f"Available columns: {df.columns.tolist()}\n"
                f"Index name: {df.index.name}\n"
                f"Index type: {type(df.index).__name__}"
            )

    df[TIMESTAMP_COL] = pd.to_datetime(
        df[TIMESTAMP_COL]
    )

    if df[TIMESTAMP_COL].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in {path}"
        )

    return df



def same_values(series_a, series_b):
    """Compare values while treating two nulls as equal."""

    equal = series_a.eq(series_b)

    both_null = series_a.isna() & series_b.isna()

    return equal | both_null


# ============================================================
# Metadata and graph construction
# ============================================================

def load_overlap_metadata():

    audit = pd.read_csv(OVERLAP_AUDIT)
    overlaps = pd.read_csv(OVERLAPS)

    for column in [
        "interval_start",
        "interval_end",
        "first_common_timestamp",
        "last_common_timestamp",
    ]:
        overlaps[column] = pd.to_datetime(
            overlaps[column]
        )

    metadata = audit.merge(
        overlaps,
        on=["well", "file_a", "file_b"],
        how="left",
        validate="one_to_one"
    )

    if metadata[
        ["interval_start", "interval_end"]
    ].isna().any().any():
        raise ValueError(
            "Some audit pairs have no matching overlap interval."
        )

    if len(metadata) != len(audit):
        raise ValueError(
            "The number of overlap records changed after merging metadata."
        )

    return metadata


def build_graph(metadata):

    # Directed graph: A -> B means A has priority over B.
    graph = defaultdict(set)

    # Undirected graph: used to identify connected components.
    undirected = defaultdict(set)

    all_files = set()

    for _, row in metadata.iterrows():

        file_a = row["file_a"]
        file_b = row["file_b"]

        if file_a == file_b:
            raise ValueError(
                f"Invalid overlap pair: {file_a} overlaps itself."
            )

        graph[file_a].add(file_b)

        undirected[file_a].add(file_b)
        undirected[file_b].add(file_a)

        all_files.update([file_a, file_b])

    # Find connected components.
    components = []
    visited = set()

    for file_name in all_files:

        if file_name in visited:
            continue

        component = set()
        queue = deque([file_name])

        visited.add(file_name)

        while queue:

            current = queue.popleft()
            component.add(current)

            for neighbor in undirected[current]:

                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        components.append(component)

    return graph, components


# ============================================================
# Topological ordering
# ============================================================

def topological_sort(component, graph, metadata):

    indegree = {
        file_name: 0
        for file_name in component
    }

    for file_a in component:

        for file_b in graph[file_a]:

            if file_b in component:
                indegree[file_b] += 1

    # Use file start timestamps to make the ordering deterministic.
    start_times = {}

    for file_name in component:

        rows = metadata[
            (metadata["file_a"] == file_name) |
            (metadata["file_b"] == file_name)
        ]

        starts = []

        for _, row in rows.iterrows():

            if row["file_a"] == file_name:
                starts.append(
                    pd.Timestamp(row["interval_start"])
                )

            if row["file_b"] == file_name:
                starts.append(
                    pd.Timestamp(row["interval_start"])
                )

        start_times[file_name] = min(starts)

    ready = sorted(
        [
            file_name
            for file_name, degree in indegree.items()
            if degree == 0
        ],
        key=lambda x: (start_times[x], x)
    )

    ordered = []

    while ready:

        current = ready.pop(0)
        ordered.append(current)

        for neighbor in graph[current]:

            if neighbor not in indegree:
                continue

            indegree[neighbor] -= 1

            if indegree[neighbor] == 0:

                ready.append(neighbor)

                ready.sort(
                    key=lambda x: (start_times[x], x)
                )

    if len(ordered) != len(component):

        raise ValueError(
            "A cycle was detected in the overlap graph. "
            "The precedence rules are contradictory. "
            f"Files involved: {component}"
        )

    return ordered


# ============================================================
# Validation
# ============================================================

def validate_pair(a, b, row):

    if row["timestamp_status"] != "OK":
        raise ValueError(
            f"Invalid timestamp status for "
            f"{row['file_a']} / {row['file_b']}: "
            f"{row['timestamp_status']}"
        )

    valid_statuses = {
        "A_FILLED_B_NULL",
        "MIXED",
    }

    for column in ["class_status", "state_status"]:

        if row[column] not in valid_statuses:
            raise ValueError(
                f"Unexpected {column}: {row[column]}"
            )

    if row["observed_timestamps"] != row["expected_timestamps"]:
        raise ValueError(
            f"Timestamp count mismatch for "
            f"{row['file_a']} / {row['file_b']}"
        )

    if set(a.columns) != set(b.columns):
        raise ValueError(
            f"Column mismatch between "
            f"{row['file_a']} and {row['file_b']}"
        )

    start = pd.Timestamp(row["interval_start"])
    end = pd.Timestamp(row["interval_end"])

    if start > end:
        raise ValueError(
            f"Invalid overlap interval: {start} > {end}"
        )

    # Extract records inside the overlap interval.
    a_overlap = a[
        a[TIMESTAMP_COL].between(start, end)
    ].copy()

    b_overlap = b[
        b[TIMESTAMP_COL].between(start, end)
    ].copy()

    # Compare records at common timestamps.
    shared = a_overlap.merge(
        b_overlap,
        on=TIMESTAMP_COL,
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    if len(shared) != row["observed_timestamps"]:
        raise ValueError(
            f"Shared timestamp count mismatch for "
            f"{row['file_a']} / {row['file_b']}: "
            f"expected {row['observed_timestamps']}, "
            f"found {len(shared)}"
        )

    # Validate class and state.
    # A must not be null when B contains a value.
    for column in LABEL_COLUMNS:

        col_a = f"{column}_a"
        col_b = f"{column}_b"

        b_only = (
            shared[col_a].isna() &
            shared[col_b].notna()
        )

        if b_only.any():
            raise ValueError(
                f"{column}: B has values where A is null in "
                f"{row['file_a']} / {row['file_b']}"
            )

        different = (
            shared[col_a].notna() &
            shared[col_b].notna() &
            ~same_values(shared[col_a], shared[col_b])
        )

        if different.any():
            raise ValueError(
                f"Conflicting {column} values in "
                f"{row['file_a']} / {row['file_b']}"
            )

    # Validate all signal columns.
    signal_columns = [
        col for col in a.columns
        if col not in LABEL_COLUMNS | {TIMESTAMP_COL}
    ]

    for column in signal_columns:

        col_a = f"{column}_a"
        col_b = f"{column}_b"

        equal = same_values(
            shared[col_a],
            shared[col_b]
        )

        if not equal.all():
            raise ValueError(
                f"Signal mismatch in '{column}' between "
                f"{row['file_a']} and {row['file_b']}"
            )

    return start, end


# ============================================================
# Component stitching
# ============================================================

def stitch_component(component, ordered_files, metadata):

    print("\n" + "=" * 65)
    print(f"Processing component with {len(component)} files")

    for file_name in ordered_files:
        print(f"  {file_name}")

    # Load every file in the component.
    dataframes = {}

    for file_name in ordered_files:

        path = resolve_parquet(file_name)

        dataframes[file_name] = read_parquet(path)

    # Identify which intervals each file loses.
    #
    # For A -> B:
    #   A is preserved.
    #   B loses records inside the overlap interval.
    excluded_intervals = defaultdict(list)

    component_metadata = metadata[
        metadata["file_a"].isin(component) &
        metadata["file_b"].isin(component)
    ]

    # Validate every edge before stitching.
    for _, row in component_metadata.iterrows():

        file_a = row["file_a"]
        file_b = row["file_b"]

        a = dataframes[file_a]
        b = dataframes[file_b]

        start, end = validate_pair(a, b, row)

        excluded_intervals[file_b].append(
            (start, end)
        )

    # Apply exclusions and concatenate the files.
    surviving_dataframes = []

    for file_name in ordered_files:

        df = dataframes[file_name].copy()

        original_rows = len(df)

        mask = pd.Series(
            True,
            index=df.index
        )

        # Remove only the intervals in which this file
        # loses to another file.
        for start, end in excluded_intervals[file_name]:

            mask &= ~df[TIMESTAMP_COL].between(
                start, end
            )

        df = df.loc[mask].copy()

        removed_rows = original_rows - len(df)

        print(
            f"  {Path(file_name).name}: "
            f"{original_rows:,} original rows, "
            f"{removed_rows:,} removed, "
            f"{len(df):,} retained"
        )

        surviving_dataframes.append(df)

    result = pd.concat(
        surviving_dataframes,
        ignore_index=True
    )

    result = result.sort_values(
        TIMESTAMP_COL
    ).reset_index(drop=True)

    # Any remaining duplicate timestamp means that
    # an overlap was not correctly represented in metadata.
    duplicates = result[
        result[TIMESTAMP_COL].duplicated(keep=False)
    ]

    if not duplicates.empty:

        duplicate_times = (
            duplicates[TIMESTAMP_COL]
            .drop_duplicates()
            .head(10)
            .tolist()
        )

        raise ValueError(
            "Duplicate timestamps remain after stitching. "
            f"Examples: {duplicate_times}"
        )

    # Generate one output file for the whole component.
    first_file = Path(ordered_files[0])
    last_file = Path(ordered_files[-1])

    output_subdir = (
        OUTPUT_DIR /
        first_file.parent
    )

    output_subdir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_name = (
        f"{first_file.stem}"
        f"__stitched__"
        f"{last_file.stem}.parquet"
    )

    output_path = output_subdir / output_name

    result.to_parquet(
        output_path,
        index=False
    )

    print(f"\n  Output: {output_path}")
    print(f"  Total rows: {len(result):,}")
    print(
        f"  Time range: "
        f"{result[TIMESTAMP_COL].min()} -> "
        f"{result[TIMESTAMP_COL].max()}"
    )

    return output_path


# ============================================================
# Main
# ============================================================

def main():

    print("Loading overlap metadata...")

    metadata = load_overlap_metadata()

    print(f"Overlap pairs found: {len(metadata)}")

    graph, components = build_graph(metadata)

    print(f"Connected components found: {len(components)}")

    # Check the graph and obtain a valid precedence order
    # for every component.
    ordered_components = []

    for component in components:

        ordered = topological_sort(
            component,
            graph,
            metadata
        )

        ordered_components.append(
            (component, ordered)
        )

    print("\nOverlap component summary:")

    for index, (component, ordered) in enumerate(
        ordered_components,
        start=1
    ):

        print(
            f"  Component {index}: "
            f"{len(component)} files"
        )

        for file_name in ordered:
            print(f"    {file_name}")

    # Resolve all files participating in overlaps.
    participating_files = set()

    for component in components:
        participating_files.update(component)

    # Do not overwrite an existing output directory.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}\n"
            "Move or remove it before running the script."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Process each connected component.
    print("\nStitching connected components...")

    for component, ordered in ordered_components:

        stitch_component(
            component,
            ordered,
            metadata
        )

    # Copy files that do not participate in overlaps.
    print("\nCopying files without overlaps...")

    all_files = list(BASE_DIR.rglob("*.parquet"))

    copied = 0

    for source in all_files:

        source = source.resolve()

        relative_path = source.relative_to(
            BASE_DIR.resolve()
        )

        # Skip all files already included in a component.
        relative_name = relative_path.as_posix()

        if relative_name in participating_files:
            continue

        destination = OUTPUT_DIR / relative_path

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(
            source,
            destination
        )

        copied += 1

    print("\n" + "=" * 65)
    print("Stitching completed.")
    print(f"Overlap pairs: {len(metadata)}")
    print(f"Connected components: {len(components)}")
    print(f"Files copied unchanged: {copied}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
