
from pathlib import Path
from itertools import combinations
import re

import numpy as np
import pandas as pd

from ThreeWToolkit.dataset import ParquetDatasetConfig

# ============================================================
# CONFIGURAÇÕES
# ============================================================
THREEW_PATH = "3W"

EXPECTED_STEP = pd.Timedelta(seconds=1)

# Tolerância para comparação de sinais numéricos.
RTOL = 1e-5
ATOL = 1e-8

OUTPUT_DIR = Path("tables/threew_temporal_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def get_well_id(file_name):
    """Extrai o identificador do poço do nome do arquivo."""
    match = re.search(r"(WELL-\d+)", str(file_name))
    return match.group(1) if match else None


def to_dataframe(data):
    """Converte dados em DataFrame preservando o índice temporal."""
    if isinstance(data, pd.DataFrame):
        return data.copy()

    if isinstance(data, pd.Series):
        return data.to_frame()

    if isinstance(data, dict):
        return pd.DataFrame(data)

    return pd.DataFrame(data)


def get_event_info(event, event_idx):
    """Extrai metadados, timestamps, sinais e labels de um evento."""

    file_name = str(event.metadata["file_name"])
    well = get_well_id(file_name)

    signal = to_dataframe(event.signal)
    label = event.label.copy()

    signal.index = pd.to_datetime(signal.index)
    label.index = pd.to_datetime(label.index)

    signal = signal.sort_index()
    label = label.sort_index()

    timestamps = label.index

    if len(timestamps) == 0:
        raise ValueError(f"Evento sem timestamps: {file_name}")

    return {
        "event_idx": event_idx,
        "well": well,
        "file_name": file_name,
        "event_class": event.metadata.get("event_class"),
        "start": timestamps.min(),
        "end": timestamps.max(),
        "n_samples": len(timestamps),
        "signal": signal,
        "label": label,
    }


def get_internal_gaps(timestamps):
    """Identifica gaps e intervalos regulares dentro de um arquivo."""

    timestamps = pd.DatetimeIndex(timestamps).sort_values().unique()
    differences = timestamps.to_series().diff().dropna()

    gaps = differences[differences > EXPECTED_STEP]
    irregular = differences[differences != EXPECTED_STEP]

    return {
        "n_gaps": len(gaps),
        "n_irregular": len(irregular),
        "gaps": gaps,
    }


def compare_values(df_a, df_b, common_timestamps):
    """
    Compara duas tabelas nos timestamps compartilhados.

    Colunas presentes em apenas um arquivo são reportadas
    separadamente.
    """

    common_columns = sorted(set(df_a.columns) & set(df_b.columns))
    only_a = sorted(set(df_a.columns) - set(df_b.columns))
    only_b = sorted(set(df_b.columns) - set(df_a.columns))

    if not common_columns:
        return {
            "equal": None,
            "n_different": None,
            "columns_compared": 0,
            "different_columns": [],
            "only_a": only_a,
            "only_b": only_b,
        }

    a = df_a.loc[common_timestamps, common_columns]
    b = df_b.loc[common_timestamps, common_columns]

    different_columns = []

    for column in common_columns:
        va = a[column]
        vb = b[column]

        if (
            pd.api.types.is_numeric_dtype(va)
            and pd.api.types.is_numeric_dtype(vb)
        ):
            equal = np.isclose(
                va.to_numpy(dtype=float),
                vb.to_numpy(dtype=float),
                rtol=RTOL,
                atol=ATOL,
                equal_nan=True,
            )
        else:
            equal = (
                va.eq(vb) | (va.isna() & vb.isna())
            ).to_numpy()

        if not np.all(equal):
            different_columns.append(column)

    n_different = len(different_columns)

    return {
        "equal": n_different == 0 and not only_a and not only_b,
        "n_different": n_different,
        "columns_compared": len(common_columns),
        "different_columns": different_columns,
        "only_a": only_a,
        "only_b": only_b,
    }


# ============================================================
# 1. LEITURA DOS EVENTOS
# ============================================================

threew = ParquetDatasetConfig(path=THREEW_PATH,
                              event_type=["real"],
                              ).build()

print("Lendo eventos...")

events_info = []

for event_idx in range(len(threew)):
    event = threew[event_idx]

    info = get_event_info(event, event_idx)
    events_info.append(info)

events_df = pd.DataFrame([
    {
        key: value
        for key, value in info.items()
        if key not in ("signal", "label")
    }
    for info in events_info
])

print(f"Total de eventos: {len(events_df)}")
print(f"Poços identificados: {events_df['well'].nunique()}")


# ============================================================
# 2. CONTINUIDADE INTERNA DE CADA ARQUIVO
# ============================================================

print("\nAnalisando continuidade interna...")

file_results = []

for info in events_info:
    timestamps = info["label"].index
    gap_info = get_internal_gaps(timestamps)

    file_results.append({
        "event_idx": info["event_idx"],
        "well": info["well"],
        "file_name": info["file_name"],
        "event_class": info["event_class"],
        "start": info["start"],
        "end": info["end"],
        "n_samples": info["n_samples"],
        "n_gaps": gap_info["n_gaps"],
        "n_irregular_intervals": gap_info["n_irregular"],
        "internal_continuity_complete": (
            gap_info["n_irregular"] == 0
        ),
        "gap_intervals": [
            str(idx) for idx in gap_info["gaps"].index
        ],
    })

file_results_df = pd.DataFrame(file_results)

file_results_df.to_csv(
    OUTPUT_DIR / "file_continuity.csv",
    index=False,
)

print("\nContinuidade interna:")
print(
    file_results_df[
        "internal_continuity_complete"
    ].value_counts(dropna=False)
)


# ============================================================
# 3. CONTINUIDADE E OVERLAP ENTRE ARQUIVOS DO MESMO POÇO
# ============================================================

print("\nAnalisando relações temporais entre arquivos...")

pair_results = []
overlap_results = []
comparison_results = []

for well, group in events_df.groupby("well"):

    well_events = [
        info for info in events_info
        if info["well"] == well
    ]

    well_events.sort(key=lambda x: x["start"])

    # Compara todos os pares, não apenas arquivos adjacentes.
    for a, b in combinations(well_events, 2):

        interval_start = max(a["start"], b["start"])
        interval_end = min(a["end"], b["end"])

        interval_overlap = interval_start <= interval_end

        timestamps_a = pd.DatetimeIndex(a["label"].index).unique()
        timestamps_b = pd.DatetimeIndex(b["label"].index).unique()

        common_timestamps = timestamps_a.intersection(
            timestamps_b
        ).sort_values()

        n_common = len(common_timestamps)

        # Diferença temporal entre arquivos adjacentes.
        # A classificação de continuidade é feita separadamente.
        pair_results.append({
            "well": well,
            "file_a": a["file_name"],
            "file_b": b["file_name"],
            "start_a": a["start"],
            "end_a": a["end"],
            "start_b": b["start"],
            "end_b": b["end"],
            "interval_overlap": interval_overlap,
            "overlap_start": (
                interval_start if interval_overlap else None
            ),
            "overlap_end": (
                interval_end if interval_overlap else None
            ),
            "n_common_timestamps": n_common,
        })

        if not interval_overlap:
            continue

        # Comparação de sinais e labels nos timestamps comuns.
        signal_comparison = compare_values(
            a["signal"],
            b["signal"],
            common_timestamps,
        )

        label_comparison = compare_values(
            a["label"].to_frame(name="label"),
            b["label"].to_frame(name="label"),
            common_timestamps,
        )

        if n_common > 0:
            overlap_start = common_timestamps.min()
            overlap_end = common_timestamps.max()
        else:
            overlap_start = interval_start
            overlap_end = interval_end

        overlap_results.append({
            "well": well,
            "file_a": a["file_name"],
            "file_b": b["file_name"],
            "interval_start": interval_start,
            "interval_end": interval_end,
            "first_common_timestamp": (
                overlap_start if n_common else None
            ),
            "last_common_timestamp": (
                overlap_end if n_common else None
            ),
            "n_common_timestamps": n_common,
        })

        comparison_results.append({
            "well": well,
            "file_a": a["file_name"],
            "file_b": b["file_name"],
            "n_common_timestamps": n_common,

            "signals_equal": signal_comparison["equal"],
            "signal_columns_compared": (
                signal_comparison["columns_compared"]
            ),
            "signal_different_columns": (
                signal_comparison["different_columns"]
            ),
            "signal_columns_only_a": signal_comparison["only_a"],
            "signal_columns_only_b": signal_comparison["only_b"],

            "labels_equal": label_comparison["equal"],
            "labels_different_columns": (
                label_comparison["different_columns"]
            ),
        })


pairs_df = pd.DataFrame(pair_results)
overlaps_df = pd.DataFrame(overlap_results)
comparisons_df = pd.DataFrame(comparison_results)


# ============================================================
# 4. CONTINUIDADE ENTRE ARQUIVOS ADJACENTES
# ============================================================

adjacent_results = []

for well, group in events_df.groupby("well"):

    well_events = [
        info for info in events_info
        if info["well"] == well
    ]

    well_events.sort(key=lambda x: x["start"])

    for a, b in zip(well_events[:-1], well_events[1:]):

        delta = b["start"] - a["end"]

        if delta == EXPECTED_STEP:
            status = "continuous"
        elif delta <= pd.Timedelta(0):
            status = "overlap"
        else:
            status = "gap"

        adjacent_results.append({
            "well": well,
            "file_a": a["file_name"],
            "file_b": b["file_name"],
            "end_a": a["end"],
            "start_b": b["start"],
            "delta": delta,
            "status": status,
        })

adjacent_df = pd.DataFrame(adjacent_results)

adjacent_df.to_csv(
    OUTPUT_DIR / "adjacent_file_continuity.csv",
    index=False,
)


# ============================================================
# 5. EXPORTAÇÃO DOS RESULTADOS
# ============================================================

pairs_df.to_csv(
    OUTPUT_DIR / "all_file_pairs.csv",
    index=False,
)

overlaps_df.to_csv(
    OUTPUT_DIR / "overlaps.csv",
    index=False,
)

comparisons_df.to_csv(
    OUTPUT_DIR / "overlap_comparisons.csv",
    index=False,
)


# ============================================================
# 6. RESUMO POR POÇO
# ============================================================

if not adjacent_df.empty:
    well_summary = (
        adjacent_df.groupby("well")["status"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )

    well_summary.to_csv(
        OUTPUT_DIR / "well_temporal_summary.csv",
        index=False,
    )

    print("\nResumo das relações entre arquivos adjacentes:")
    print(adjacent_df["status"].value_counts())

if not comparisons_df.empty:
    print("\nComparação dos overlaps:")

    print(
        comparisons_df[
            ["signals_equal", "labels_equal"]
        ].value_counts(dropna=False)
    )

    different = comparisons_df[
        (comparisons_df["signals_equal"] == False)
        | (comparisons_df["labels_equal"] == False)
    ]

    print(
        f"\nOverlaps com divergências: {len(different)}"
    )

print(f"\nResultados salvos em: {OUTPUT_DIR.resolve()}")
