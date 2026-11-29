import pandas as pd
import numpy as np
from pathlib import Path

EXPECTED_SCHEMAS: dict[str, set[str]] = {
    "scenario_catalog": {"scenario_id", "actual_pedestrian", "object_distance_m", "visibility", "weather",
                         "annotation_status"},
    "fleet_runs": {"fleet_run_id", "scenario_id", "vehicle_variant"},
    "model_predictions": {"fleet_run_id", "model_version", "predicted_pedestrian", "confidence",
                          "inference_latency_ms"},
    "network_events": {"event_id", "fleet_run_id", "network", "expected_max_gap_ms", "observed_gap_ms"},
    "ecu_manifest": {"vehicle_variant", "ecu"},
    "diagnostic_snapshots": {"fleet_run_id", "ecu"},
}


def load_datasets(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    """Carga todos los CSV del paquete de datos."""
    path = Path(data_dir)
    files = list(EXPECTED_SCHEMAS.keys())
    return {name: pd.read_csv(path / f"{name}.csv") for name in files}


def validate_schemas(datasets: dict[str, pd.DataFrame]) -> dict[str, list[str]]:
    """Verifica que cada CSV contenga al menos las columnas clave esperadas."""
    missing_by_table: dict[str, list[str]] = {}
    for table, required_cols in EXPECTED_SCHEMAS.items():
        actual_cols = set(datasets[table].columns)
        missing = sorted(required_cols - actual_cols)
        if missing:
            missing_by_table[table] = missing
    return missing_by_table


def audit_scenario_catalog(df_scenarios: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Valida reglas de dominio y consistencia en scenario_catalog.csv:
    1. actual_pedestrian debe ser 0 (absent) o 1 (present).
    2. object_distance_m debe estar vacío (NaN) cuando actual_pedestrian == 0.
    3. object_distance_m debe tener un valor numérico >= 0 cuando actual_pedestrian == 1.
    """
    invalid_pedestrian_flag = df_scenarios[
        ~df_scenarios["actual_pedestrian"].isin([0, 1])
    ].copy()

    no_ped_with_distance = df_scenarios[
        (df_scenarios["actual_pedestrian"] == 0)
        & (df_scenarios["object_distance_m"].notna())
        ].copy()

    distance_numeric = pd.to_numeric(df_scenarios["object_distance_m"], errors="coerce")
    ped_missing_distance = df_scenarios[
        (df_scenarios["actual_pedestrian"] == 1)
        & (distance_numeric.isna() | (distance_numeric < 0))
        ].copy()

    return {
        "invalid_pedestrian_flag": invalid_pedestrian_flag,
        "no_ped_with_distance": no_ped_with_distance,
        "ped_missing_distance": ped_missing_distance,
    }


def audit_model_predictions(df_preds: pd.DataFrame) -> dict:
    """
    Identifica duplicados exactos, duplicados conflictivos (misma llave
    fleet_run_id + model_version con distintos valores) y registros faltantes.
    Regla README:
    - Duplicados exactos pueden excluirse tras ser reportados.
    - Duplicados conflictivos invalidan las métricas afectadas.
    """
    key_cols = ["fleet_run_id", "model_version"]

    # 1. Duplicados exactos en todas las columnas
    exact_dups = df_preds[df_preds.duplicated(keep=False)]

    # 2. Duplicados por llave primaria que NO son duplicados exactos (conflictivos)
    key_dups = df_preds[df_preds.duplicated(subset=key_cols, keep=False)]
    conflicting_dups = key_dups.drop(exact_dups.index)

    # 3. Eliminar duplicados exactos tras reportarlos y excluir llaves conflictivas de métricas limpias
    no_exact = df_preds.drop_duplicates(keep="first").copy()
    conflicting_keys = set(zip(conflicting_dups["fleet_run_id"], conflicting_dups["model_version"]))

    is_conflicting_key = no_exact.apply(
        lambda r: (r["fleet_run_id"], r["model_version"]) in conflicting_keys, axis=1
    )
    valid_predictions = no_exact[~is_conflicting_key].copy()

    # 4. Verificar emparejamiento entre versiones de modelo
    pivot_versions = valid_predictions.pivot(
        index="fleet_run_id", columns="model_version", values="predicted_pedestrian"
    )
    missing_pairs = pivot_versions[pivot_versions.isna().any(axis=1)]

    return {
        "exact_duplicates": exact_dups,
        "conflicting_duplicates": conflicting_dups,
        "missing_version_pairs": missing_pairs,
        "clean_predictions": no_exact,
        "valid_predictions_no_conflicts": valid_predictions,
    }


def _compute_classification_metrics(df: pd.DataFrame) -> dict:
    """Calcula TP, FP, TN, FN, Precision, Recall, FNR y latencia p95 para un subconjunto."""
    if df.empty:
        return {
            "count": 0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
            "precision": None,
            "recall": None,
            "fnr": None,
            "p95_latency_ms": None,
        }

    y_true = df["actual_pedestrian"] == 1
    y_pred = df["predicted_pedestrian"] == 1

    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    fn = int((y_true & ~y_pred).sum())

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    fnr = round(fn / (tp + fn), 4) if (tp + fn) > 0 else None

    latencies = pd.to_numeric(df["inference_latency_ms"], errors="coerce").dropna()
    p95_lat = round(float(np.percentile(latencies, 95)), 2) if not latencies.empty else None

    return {
        "count": len(df),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "fnr": fnr,
        "p95_latency_ms": p95_lat,
    }


def compare_models_by_slices(
        df_scenarios: pd.DataFrame,
        df_runs: pd.DataFrame,
        df_valid_preds: pd.DataFrame,
        slice_cols: list[str] | None = None,
        exclude_review: bool = True,
        paired_only: bool = True,
) -> tuple[pd.DataFrame, int, int]:
    """
    Compara versiones de modelo (2.4.1 vs 2.5.0) reportando precision, recall,
    false-negative rate y latencia p95 a nivel global y por slices.
    - paired_only=True restringe la comparación a los fleet_run_id presentes en
      ambas versiones de modelo (2.4.1 y 2.5.0) para garantizar una comparativa justa.
    Devuelve: (df_metricas, cantidad_filas_review_excluidas, runs_emparejados).
    """
    if slice_cols is None:
        slice_cols = ["vehicle_variant", "visibility", "weather"]

    merged = (
        df_valid_preds.merge(df_runs, on="fleet_run_id", how="inner")
        .merge(df_scenarios, on="scenario_id", how="inner")
    )

    if paired_only:
        versions_per_run = merged.groupby("fleet_run_id")["model_version"].nunique()
        paired_runs = versions_per_run[versions_per_run == 2].index
        merged = merged[merged["fleet_run_id"].isin(paired_runs)].copy()

    paired_runs_count = int(merged["fleet_run_id"].nunique())

    review_excluded_count = 0
    if "annotation_status" in merged.columns:
        is_review = merged["annotation_status"].astype(str).str.lower() == "review"
        review_excluded_count = int(is_review.sum()) if exclude_review else 0
        if exclude_review:
            merged = merged[~is_review].copy()

    rows = []
    for version, group in merged.groupby("model_version"):
        metrics = _compute_classification_metrics(group)
        rows.append({
            "review_mode": "excluded" if exclude_review else "included",
            "paired_only": paired_only,
            "slice_type": "OVERALL",
            "slice_value": "ALL",
            "model_version": str(version),
            **metrics,
        })

    for col in slice_cols:
        if col not in merged.columns:
            continue
        for (version, slice_val), group in merged.groupby(["model_version", col], dropna=False):
            metrics = _compute_classification_metrics(group)
            rows.append({
                "review_mode": "excluded" if exclude_review else "included",
                "paired_only": paired_only,
                "slice_type": col,
                "slice_value": str(slice_val),
                "model_version": str(version),
                **metrics,
            })

    return pd.DataFrame(rows), review_excluded_count, paired_runs_count


def build_dual_review_comparison(
        df_scenarios: pd.DataFrame,
        df_runs: pd.DataFrame,
        df_valid_preds: pd.DataFrame,
        slice_cols: list[str] | None = None,
        paired_only: bool = True,
) -> dict:
    """
    Genera el reporte dual sobre capturas emparejadas:
    1. Sin etiquetas 'review' (ground truth cauteloso / principal).
    2. Incluyendo etiquetas 'review' (sensibilidad ante etiquetas dudosas).
    """
    df_without_review, excluded_count, paired_runs_count = compare_models_by_slices(
        df_scenarios,
        df_runs,
        df_valid_preds,
        slice_cols=slice_cols,
        exclude_review=True,
        paired_only=paired_only,
    )
    df_with_review, _, _ = compare_models_by_slices(
        df_scenarios,
        df_runs,
        df_valid_preds,
        slice_cols=slice_cols,
        exclude_review=False,
        paired_only=paired_only,
    )

    combined = pd.concat([df_without_review, df_with_review], ignore_index=True)

    return {
        "without_review": df_without_review,
        "with_review": df_with_review,
        "combined": combined,
        "review_rows_excluded": excluded_count,
        "paired_runs_count": paired_runs_count,
    }


def check_risk_priority_misses(
        df_scenarios: pd.DataFrame,
        df_runs: pd.DataFrame,
        df_preds: pd.DataFrame,
) -> pd.DataFrame:
    """
    Regla: Caso prioritario de riesgo = actual_pedestrian == 1 AND
    (visibility == 'low' OR object_distance_m <= 20).
    Marca falsos negativos (predicted_pedestrian == 0) y conserva annotation_status.
    """
    merged = (
        df_runs.merge(df_scenarios, on="scenario_id", how="left")
        .merge(df_preds, on="fleet_run_id", how="inner")
    )

    is_pedestrian = merged["actual_pedestrian"] == 1
    is_low_vis = merged["visibility"].astype(str).str.lower() == "low"
    is_close = pd.to_numeric(merged["object_distance_m"], errors="coerce") <= 20

    risk_cases = merged[is_pedestrian & (is_low_vis | is_close)].copy()
    missed = risk_cases[risk_cases["predicted_pedestrian"] == 0].copy()
    return missed


def evaluate_p95_latency(df_preds: pd.DataFrame, threshold_ms: float = 150.0) -> dict:
    """Calcula la latencia p95 por versión de modelo y evalúa contra el límite de 150 ms."""
    results = {}
    if df_preds.empty or "inference_latency_ms" not in df_preds.columns:
        return results

    for version, group in df_preds.groupby("model_version", dropna=False):
        values = pd.to_numeric(group["inference_latency_ms"], errors="coerce").dropna()
        if values.empty:
            results[str(version)] = {
                "p95_ms": None,
                "passes_limit": False
            }
            continue

        p95 = float(np.percentile(values, 95))
        results[str(version)] = {
            "p95_ms": round(p95, 2),
            "passes_limit": bool(p95 <= threshold_ms)
        }
    return results


def check_network_gaps(df_network: pd.DataFrame) -> pd.DataFrame:
    """
    Regla: Cada fila tiene su propio expected_max_gap_ms.
    Identifica observaciones donde observed_gap_ms lo excede.
    """
    violations = df_network[
        df_network["observed_gap_ms"] > df_network["expected_max_gap_ms"]
        ].copy()
    return violations


def investigate_vehicle_context(
        df_network: pd.DataFrame,
        df_runs: pd.DataFrame,
        df_manifest: pd.DataFrame,
        df_diagnostics: pd.DataFrame,
) -> pd.DataFrame:
    """
    Cruza las violaciones de tiempo de red con fleet_runs, ecu_manifest y
    diagnostic_snapshots para correlacionar retrasos con estado de bus/enlace,
    pérdida de paquetes, estado de servicio, sincronización temporal y versión de ECU.
    """
    violations = check_network_gaps(df_network)
    if violations.empty:
        return violations

    enriched = violations.merge(df_runs, on="fleet_run_id", how="left")

    # Si network_events o diagnostic_snapshots incluyen 'ecu', enriquecemos con manifest y snapshots
    if "ecu" in enriched.columns:
        enriched = enriched.merge(
            df_manifest, on=["vehicle_variant", "ecu"], how="left", suffixes=("", "_manifest")
        ).merge(
            df_diagnostics, on=["fleet_run_id", "ecu"], how="left", suffixes=("", "_diag")
        )
    else:
        # Si no hay columna ecu directa en network_events, asociamos los diagnósticos del run
        enriched = enriched.merge(
            df_diagnostics, on="fleet_run_id", how="left", suffixes=("", "_diag")
        )
        if "ecu" in enriched.columns:
            enriched = enriched.merge(
                df_manifest, on=["vehicle_variant", "ecu"], how="left", suffixes=("", "_manifest")
            )

    return enriched


def summarize_vehicle_context_signals(
        df_network: pd.DataFrame,
        df_runs: pd.DataFrame,
        df_manifest: pd.DataFrame,
        df_diagnostics: pd.DataFrame,
) -> dict:
    """
    Analiza los eventos de red (CAN y Ethernet) y los cruza con fleet_runs,
    ecu_manifest y diagnostic_snapshots para resumir correlaciones con:
    - counters / error_frames
    - bus_off
    - link_state
    - packet_loss
    - service_state
    - time_sync
    - vehicle_variant y versiones de ECU
    """
    net = df_network.copy()
    net["is_gap_violation"] = net["observed_gap_ms"] > net["expected_max_gap_ms"]

    # Enriquecer toda la tabla de eventos con variante de vehículo y diagnósticos/ECU
    enriched_all = net.merge(df_runs, on="fleet_run_id", how="left")

    if "ecu" in enriched_all.columns:
        enriched_all = enriched_all.merge(
            df_manifest, on=["vehicle_variant", "ecu"], how="left", suffixes=("", "_manifest")
        ).merge(
            df_diagnostics, on=["fleet_run_id", "ecu"], how="left", suffixes=("", "_diag")
        )
    else:
        enriched_all = enriched_all.merge(
            df_diagnostics, on="fleet_run_id", how="left", suffixes=("", "_diag")
        )
        if "ecu" in enriched_all.columns:
            enriched_all = enriched_all.merge(
                df_manifest, on=["vehicle_variant", "ecu"], how="left", suffixes=("", "_manifest")
            )

    # 1. Resumen por tipo de red (CAN vs Ethernet) y canal
    group_cols_bus = [c for c in ["network", "channel", "signal_or_service"] if c in enriched_all.columns]
    bus_summary = (
        enriched_all.groupby(group_cols_bus, dropna=False)
        .agg(
            total_events=("event_id", "count"),
            gap_violations=("is_gap_violation", "sum"),
            max_observed_gap_ms=("observed_gap_ms", "max"),
            max_expected_gap_ms=("expected_max_gap_ms", "max"),
        )
        .reset_index()
    )
    bus_summary["violation_rate"] = (
            bus_summary["gap_violations"] / bus_summary["total_events"]
    ).round(4)

    # 2. Correlación con señales diagnósticas y de estado (bus_off, link, packet_loss, service, time_sync, counters)
    candidate_signal_cols = [
        col for col in enriched_all.columns
        if any(
            kw in col.lower()
            for kw in ["bus_off", "error", "counter", "drop", "loss", "link", "service", "sync", "clock", "ptp"]
        )
    ]

    signal_correlations = {}
    for col in candidate_signal_cols:
        # Comparar distribución del indicador entre eventos con violación de gap vs eventos normales
        ct = pd.crosstab(
            enriched_all["is_gap_violation"],
            enriched_all[col].fillna("MISSING"),
            margins=False,
        )
        signal_correlations[col] = ct

    # 3. Resumen por variante de vehículo y versión de ECU (si existe columna de versión)
    version_cols = [c for c in enriched_all.columns if
                    "version" in c.lower() or "sw_" in c.lower() or "fw_" in c.lower()]
    ecu_group_cols = [c for c in ["vehicle_variant", "ecu", *version_cols] if c in enriched_all.columns]

    ecu_summary = pd.DataFrame()
    if ecu_group_cols:
        ecu_summary = (
            enriched_all.groupby(ecu_group_cols, dropna=False)
            .agg(
                total_events=("event_id", "count"),
                gap_violations=("is_gap_violation", "sum"),
            )
            .reset_index()
        )
        ecu_summary["violation_rate"] = (
                ecu_summary["gap_violations"] / ecu_summary["total_events"]
        ).round(4)

    return {
        "enriched_events": enriched_all,
        "bus_summary": bus_summary.sort_values("gap_violations", ascending=False),
        "signal_correlations": signal_correlations,
        "ecu_summary": ecu_summary.sort_values("gap_violations",
                                               ascending=False) if not ecu_summary.empty else ecu_summary,
        "detected_signal_columns": candidate_signal_cols,
    }