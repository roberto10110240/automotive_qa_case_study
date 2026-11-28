import pytest
import pandas as pd
from src.qa_analyzer import (
    load_datasets,
    validate_schemas,
    audit_scenario_catalog,
    audit_model_predictions,
	summarize_vehicle_context_signals,
	build_dual_review_comparison,
    check_risk_priority_misses,
    evaluate_p95_latency,
    check_network_gaps,
    investigate_vehicle_context,
)


@pytest.fixture(scope="module")
def datasets():
    return load_datasets("data")


@pytest.fixture(scope="module")
def prediction_audit(datasets):
    return audit_model_predictions(datasets["model_predictions"])


@pytest.mark.data_quality
def test_csv_schemas(datasets):
    """Verifica que todos los CSV tengan las columnas esperadas según el README."""
    missing = validate_schemas(datasets)
    assert not missing, f"Columnas faltantes detectadas por tabla: {missing}"


@pytest.mark.data_quality
def test_scenario_catalog_pedestrian_values(datasets):
    """Verifica que actual_pedestrian solo contenga 0 (absent) o 1 (present)."""
    audit = audit_scenario_catalog(datasets["scenario_catalog"])
    invalid = audit["invalid_pedestrian_flag"]

    assert invalid.empty, (
        f"Se encontraron {len(invalid)} escenarios con valores inválidos en actual_pedestrian:\n"
        f"{invalid[['scenario_id', 'actual_pedestrian']]}"
    )


@pytest.mark.data_quality
def test_scenario_catalog_distance_consistency(datasets):
    """
    Verifica que object_distance_m esté en blanco cuando actual_pedestrian == 0
    y presente cuando actual_pedestrian == 1.
    """
    audit = audit_scenario_catalog(datasets["scenario_catalog"])
    unexpected_dist = audit["no_ped_with_distance"]
    missing_dist = audit["ped_missing_distance"]

    assert unexpected_dist.empty, (
        f"Se encontraron {len(unexpected_dist)} escenarios sin peatón (0) que tienen object_distance_m:\n"
        f"{unexpected_dist[['scenario_id', 'actual_pedestrian', 'object_distance_m']]}"
    )

    assert missing_dist.empty, (
        f"Se encontraron {len(missing_dist)} escenarios con peatón (1) sin object_distance_m válido:\n"
        f"{missing_dist[['scenario_id', 'actual_pedestrian', 'object_distance_m']]}"
    )


@pytest.mark.integrity
@pytest.mark.parametrize(
    "child_table, parent_table, join_keys",
    [
        ("fleet_runs", "scenario_catalog", ["scenario_id"]),
        ("model_predictions", "fleet_runs", ["fleet_run_id"]),
        ("diagnostic_snapshots", "ecu_manifest", ["vehicle_variant", "ecu"]),
        ("diagnostic_snapshots", "fleet_runs", ["fleet_run_id"]),
        ("network_events", "fleet_runs", ["fleet_run_id"]),
    ],
)
def test_referential_integrity(datasets, child_table, parent_table, join_keys):
    """Verifica de forma parametrizada que no existan llaves foráneas huérfanas."""
    child_df = datasets[child_table]
    parent_df = datasets[parent_table][join_keys].drop_duplicates()

    merged = child_df.merge(parent_df, on=join_keys, how="left", indicator=True)
    orphans = merged[merged["_merge"] != "both"]

    assert orphans.empty, (
        f"Se encontraron {len(orphans)} registros huérfanos en '{child_table}' "
        f"sin coincidencia en '{parent_table}' por {join_keys}:\n"
        f"{orphans[join_keys].drop_duplicates()}"
    )


@pytest.mark.data_quality
def test_data_quality_edge_cases(prediction_audit):
    """
    Reporta duplicados exactos y pares faltantes, y falla si existen
    duplicados conflictivos que invalidan los resultados.
    """
    exact_dups = prediction_audit["exact_duplicates"]
    missing_pairs = prediction_audit["missing_version_pairs"]
    conflicting_dups = prediction_audit["conflicting_duplicates"]

    if not exact_dups.empty:
        print(f"\n[INFO] Duplicados exactos detectados ({len(exact_dups)} filas):\n{exact_dups}")

    if not missing_pairs.empty:
        print(f"\n[WARN] Ejecuciones sin par completo 2.4.1 / 2.5.0:\n{missing_pairs}")

    assert conflicting_dups.empty, (
        f"Duplicados conflictivos detectados ({len(conflicting_dups)} filas) — invalidan métricas:\n"
        f"{conflicting_dups}"
    )


@pytest.mark.performance
@pytest.mark.parametrize("model_version", ["2.4.1", "2.5.0"])
def test_p95_inference_latency_by_model(prediction_audit, model_version):
    """Evalúa de forma independiente que cada versión de modelo cumpla el límite p95 de 150 ms."""
    latency_report = evaluate_p95_latency(
        prediction_audit["valid_predictions_no_conflicts"], threshold_ms=150.0
    )

    assert model_version in latency_report, f"No hay registros para la versión {model_version}"
    metrics = latency_report[model_version]
    assert metrics["passes_limit"], (
        f"Modelo {model_version} excede el límite p95 de 150.0 ms: "
        f"valor observado = {metrics['p95_ms']} ms"
    )

@pytest.mark.safety
def test_model_slice_comparison_report(datasets, prediction_audit):
    """
    Genera y verifica el reporte dual (excluyendo vs. incluyendo annotation_status='review')
    de precision, recall, FNR y latencia p95 entre 2.4.1 y 2.5.0 global y por slices.
    """
    dual_report = build_dual_review_comparison(
        datasets["scenario_catalog"],
        datasets["fleet_runs"],
        prediction_audit["valid_predictions_no_conflicts"],
    )

    assert not dual_report["without_review"].empty, (
        "No se pudieron calcular métricas excluyendo 'review'."
    )
    assert not dual_report["with_review"].empty, (
        "No se pudieron calcular métricas incluyendo 'review'."
    )

    print(f"\n[PAIRED RUNS] Capturas emparejadas (2.4.1 y 2.5.0 presentes): {dual_report['paired_runs_count']}")
    print(f"\n[REVIEW IMPACT] Filas con annotation_status='review' excluidas del análisis principal: {dual_report['review_rows_excluded']}")
    print(f"\n[METRICS — EXCLUDING 'review']\n{dual_report['without_review'].to_string(index=False)}")
    print(f"\n[METRICS — INCLUDING 'review']\n{dual_report['with_review'].to_string(index=False)}")

@pytest.mark.safety
@pytest.mark.parametrize("model_version", ["2.4.1", "2.5.0"])
def test_risk_priority_detections_by_model(datasets, prediction_audit, model_version):
    """
    Evalúa falsos negativos en casos prioritarios de riesgo por versión de modelo,
    separando las etiquetas verificadas de las marcadas como 'review'.
    """
    valid_preds = prediction_audit["valid_predictions_no_conflicts"]
    model_preds = valid_preds[valid_preds["model_version"].astype(str) == model_version]

    misses = check_risk_priority_misses(
        datasets["scenario_catalog"],
        datasets["fleet_runs"],
        model_preds,
    )

    confirmed_misses = misses[misses["annotation_status"] != "review"]
    review_misses = misses[misses["annotation_status"] == "review"]

    if not review_misses.empty:
        print(
            f"\n[CAUTION] Modelo {model_version} - Falsos negativos en estado 'review' "
            f"({len(review_misses)}):\n"
            f"{review_misses[['fleet_run_id', 'scenario_id', 'visibility', 'object_distance_m']]}"
        )

    assert confirmed_misses.empty, (
        f"Modelo {model_version} falló en {len(confirmed_misses)} casos prioritarios confirmados:\n"
        f"{confirmed_misses[['fleet_run_id', 'scenario_id', 'visibility', 'object_distance_m', 'confidence']]}"
    )


@pytest.mark.network
@pytest.mark.parametrize("network_type", ["CAN", "Ethernet"])
def test_network_event_gaps_by_bus(datasets, network_type):
    """Valida por tipo de red que ninguna observación exceda su expected_max_gap_ms."""
    df_net = datasets["network_events"]
    subset = df_net[df_net["network"].astype(str).str.contains(network_type, case=False, na=False)]

    violations = check_network_gaps(subset)
    cols_to_show = [
        c for c in [
            "event_id", "fleet_run_id", "channel", "signal_or_service",
            "expected_max_gap_ms", "observed_gap_ms", "error_frames", "bus_off"
        ]
        if c in violations.columns
    ]
    assert violations.empty, (
        f"Red {network_type}: {len(violations)} violaciones de expected_max_gap_ms:\n"
        f"{violations[cols_to_show]}"
    )


@pytest.mark.network
def test_vehicle_context_correlation(datasets):
    """
    Cruza eventos de red con fleet_runs, ecu_manifest y diagnostic_snapshots
    para resumir correlaciones con bus_off, link state, packet loss, service state,
    time-sync y versiones de ECU antes de liberar.
    """
    summary = summarize_vehicle_context_signals(
        datasets["network_events"],
        datasets["fleet_runs"],
        datasets["ecu_manifest"],
        datasets["diagnostic_snapshots"],
    )

    assert not summary["bus_summary"].empty, "No se generó resumen de eventos de red."

    print(f"\n[NETWORK SUMMARY BY BUS/SIGNAL]\n{summary['bus_summary'].to_string(index=False)}")

    if not summary["ecu_summary"].empty:
        print(f"\n[NETWORK VIOLATIONS BY VEHICLE/ECU]\n{summary['ecu_summary'].to_string(index=False)}")

    for col, table in summary["signal_correlations"].items():
        print(f"\n[CORRELATION: is_gap_violation vs {col}]\n{table.to_string()}")

@pytest.mark.data_quality
def test_mixed_exact_and_conflicting_duplicates_count():
    """
    Verifica que cuando una misma llave (fleet_run_id, model_version) tiene
    duplicados exactos mezclados con una fila divergente (ej. 2 idénticas + 1 distinta),
    se reporten las 3 filas en conflicting_duplicates y toda la llave quede fuera
    de valid_predictions_no_conflicts.
    """
    df_mixed = pd.DataFrame([
        # Llave mixta: 2 filas exactas + 1 conflictiva = 3 filas afectadas
        {"fleet_run_id": "RUN_MIXED", "model_version": "2.5.0", "predicted_pedestrian": 1, "confidence": 0.91, "inference_latency_ms": 40.0},
        {"fleet_run_id": "RUN_MIXED", "model_version": "2.5.0", "predicted_pedestrian": 1, "confidence": 0.91, "inference_latency_ms": 40.0},
        {"fleet_run_id": "RUN_MIXED", "model_version": "2.5.0", "predicted_pedestrian": 0, "confidence": 0.35, "inference_latency_ms": 42.0},
        # Llave limpia para RUN_MIXED en 2.4.1
        {"fleet_run_id": "RUN_MIXED", "model_version": "2.4.1", "predicted_pedestrian": 1, "confidence": 0.88, "inference_latency_ms": 38.0},
        # Llave con duplicado exacto puro (2 filas idénticas -> debe deduplicarse a 1)
        {"fleet_run_id": "RUN_EXACT", "model_version": "2.4.1", "predicted_pedestrian": 0, "confidence": 0.12, "inference_latency_ms": 35.0},
        {"fleet_run_id": "RUN_EXACT", "model_version": "2.4.1", "predicted_pedestrian": 0, "confidence": 0.12, "inference_latency_ms": 35.0},
        {"fleet_run_id": "RUN_EXACT", "model_version": "2.5.0", "predicted_pedestrian": 0, "confidence": 0.10, "inference_latency_ms": 36.0},
    ])

    audit = audit_model_predictions(df_mixed)

    # 1. Las 3 filas de RUN_MIXED (2.5.0) deben reportarse como conflictivas
    assert len(audit["conflicting_duplicates"]) == 3
    assert (audit["conflicting_duplicates"]["fleet_run_id"] == "RUN_MIXED").all()

    # 2. Solo las 2 filas de RUN_EXACT (2.4.1) deben quedar en exact_duplicates
    assert len(audit["exact_duplicates"]) == 2
    assert (audit["exact_duplicates"]["fleet_run_id"] == "RUN_EXACT").all()

    # 3. Ninguna fila de (RUN_MIXED, 2.5.0) debe sobrevivir en valid_predictions_no_conflicts
    valid = audit["valid_predictions_no_conflicts"]
    assert not ((valid["fleet_run_id"] == "RUN_MIXED") & (valid["model_version"] == "2.5.0")).any()
    assert len(valid) == 3  # (RUN_MIXED, 2.4.1), (RUN_EXACT, 2.4.1), (RUN_EXACT, 2.5.0)