
from pathlib import Path
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

DATASETS = {
    "original": Path("/home/bruno.martins/dataset"),
    "modified": Path(
        "/home/bruno.martins/projeto_mestrado/"
        "unsupervised_learning/unlabeled_dataset_without_3w"
    ),
}

OUTPUT_DIR = Path("./nan_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# None = inspect every column in each Parquet file.
# Alternatively, specify the 14 signal columns.
SIGNAL_COLUMNS = None

# ============================================================
# INSPECTION
# ============================================================

def inspect_dataset(dataset_name: str, dataset_path: Path):
    print("\n" + "=" * 80)
    print(f"DATASET: {dataset_name.upper()}")
    print(f"PATH: {dataset_path}")
    print("=" * 80)

    if not dataset_path.exists():
        print(f"[ERROR] Directory not found: {dataset_path}")
        return None, None

    files = sorted(dataset_path.rglob("*.parquet"))

    if not files:
        print("[ERROR] No Parquet files found.")
        return None, None

    print(f"Total Parquet files: {len(files)}")

    file_results = []
    global_non_nan_counts = {}
    global_total_counts = {}
    all_columns = set()

    for file_path in files:
        try:
            df = pd.read_parquet(file_path)

            if SIGNAL_COLUMNS is not None:
                selected_columns = [
                    col for col in SIGNAL_COLUMNS
                    if col in df.columns
                ]
                df = df[selected_columns]

            all_columns.update(df.columns)

            nan_columns = [
                col for col in df.columns
                if df[col].isna().all()
            ]

            for col in df.columns:
                global_non_nan_counts[col] = (
                    global_non_nan_counts.get(col, 0)
                    + int(df[col].notna().sum())
                )
                global_total_counts[col] = (
                    global_total_counts.get(col, 0)
                    + len(df)
                )

            result = {
                "dataset": dataset_name,
                "file": file_path.name,
                "relative_path": str(file_path.relative_to(dataset_path)),
                "rows": len(df),
                "columns": len(df.columns),
                "all_nan_columns_count": len(nan_columns),
                "all_nan_columns": ", ".join(nan_columns),
                "empty_file": len(df) == 0,
            }

            file_results.append(result)

            if nan_columns:
                print(
                    f"[ALL-NaN] {file_path.name}: "
                    f"{len(nan_columns)} columns"
                )
                for col in nan_columns:
                    print(f"    - {col}")

            if len(df) == 0:
                print(f"[EMPTY FILE] {file_path.name}")

        except Exception as exc:
            print(f"[ERROR] {file_path}: {exc}")

            file_results.append({
                "dataset": dataset_name,
                "file": file_path.name,
                "relative_path": str(file_path.relative_to(dataset_path)),
                "rows": None,
                "columns": None,
                "all_nan_columns_count": None,
                "all_nan_columns": None,
                "empty_file": None,
            })

    # ========================================================
    # GLOBAL COLUMN ANALYSIS
    # ========================================================

    global_results = []

    print("\nGLOBAL COLUMN ANALYSIS")
    print("-" * 80)

    for col in sorted(all_columns):
        non_nan = global_non_nan_counts.get(col, 0)
        total = global_total_counts.get(col, 0)

        result = {
            "dataset": dataset_name,
            "column": col,
            "total_values": total,
            "non_nan_values": non_nan,
            "nan_values": total - non_nan,
            "nan_percentage": (
                100 * (total - non_nan) / total
                if total else None
            ),
            "globally_all_nan": non_nan == 0,
        }

        global_results.append(result)

        if non_nan == 0:
            print(f"[GLOBAL ALL-NaN] {col}")
        else:
            print(
                f"{col}: {non_nan:,}/{total:,} valid values "
                f"({100 * non_nan / total:.2f}%)"
            )

    if not any(r["non_nan_values"] == 0 for r in global_results):
        print("[OK] No globally all-NaN columns.")

    return pd.DataFrame(file_results), pd.DataFrame(global_results)


# ============================================================
# RUN BOTH DATASETS
# ============================================================

all_file_results = []
all_global_results = []

for dataset_name, dataset_path in DATASETS.items():
    file_df, global_df = inspect_dataset(
        dataset_name,
        dataset_path,
    )

    if file_df is not None:
        all_file_results.append(file_df)

    if global_df is not None:
        all_global_results.append(global_df)


# ============================================================
# SAVE REPORTS
# ============================================================

if all_file_results:
    files_report = pd.concat(
        all_file_results,
        ignore_index=True,
    )

    output_file = OUTPUT_DIR / "file_nan_report.csv"
    files_report.to_csv(output_file, index=False)

    print(f"\n[CSV] File report: {output_file.resolve()}")

if all_global_results:
    global_report = pd.concat(
        all_global_results,
        ignore_index=True,
    )

    output_file = OUTPUT_DIR / "global_nan_report.csv"
    global_report.to_csv(output_file, index=False)

    print(f"[CSV] Global report: {output_file.resolve()}")


# ============================================================
# COMPARISON
# ============================================================

if all_file_results:
    print("\n" + "=" * 80)
    print("DATASET COMPARISON")
    print("=" * 80)

    for dataset_name in DATASETS:
        subset = files_report[
            files_report["dataset"] == dataset_name
        ]

        valid = subset["all_nan_columns_count"].dropna()

        if len(valid):
            affected = (valid > 0).sum()

            print(f"\n{dataset_name.upper()}")
            print(f"Files inspected: {len(subset)}")
            print(f"Files with all-NaN columns: {affected}")
            print(f"Files without all-NaN columns: {(valid == 0).sum()}")
            print(f"Total all-NaN columns across files: {valid.sum()}")

    if set(DATASETS).issubset(set(files_report["dataset"])):
        original = files_report[
            files_report["dataset"] == "original"
        ]
        modified = files_report[
            files_report["dataset"] == "modified"
        ]

        original_files = set(original["relative_path"])
        modified_files = set(modified["relative_path"])

        print("\nFILE SET COMPARISON")
        print("-" * 80)
        print(f"Original files: {len(original_files)}")
        print(f"Modified files: {len(modified_files)}")
        print(f"Common paths: {len(original_files & modified_files)}")
        print(f"Only original: {len(original_files - modified_files)}")
        print(f"Only modified: {len(modified_files - original_files)}")

        for path in sorted(original_files - modified_files):
            print(f"[ONLY ORIGINAL] {path}")

        for path in sorted(modified_files - original_files):
            print(f"[ONLY MODIFIED] {path}")

print("\nAnalysis completed.")
