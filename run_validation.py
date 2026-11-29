import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from src.qa_analyzer import (
    EXPECTED_SCHEMAS,
    load_datasets,
    validate_schemas,
    audit_scenario_catalog,
    audit_model_predictions,
    build_dual_review_comparison,
    check_risk_priority_misses,
    evaluate_p95_latency,
    check_network_gaps,
    summarize_vehicle_context_signals,
)


def check_referential_integrity_summary(datasets: dict[str, pd.DataFrame]) -> list[dict]:
    """Evalúa todas las relaciones de llaves foráneas definidas en el paquete de datos."""
    relations = [
        ("fleet_runs", "scenario_catalog", ["scenario_id"]),
        ("model_predictions", "fleet_runs", ["fleet_run_id"]),
        ("diagnostic_snapshots", "ecu_manifest", ["vehicle_variant", "ecu"]),
        ("diagnostic_snapshots", "fleet_runs", ["fleet_run_id"]),
        ("network_events", "fleet_runs", ["fleet_run_id"]),
    ]
    results = []
    for child_table, parent_table, join_keys in relations:
        child_df = datasets[child_table]
        parent_df = datasets[parent_table][join_keys].drop_duplicates()
        merged = child_df.merge(parent_df, on=join_keys, how="left", indicator=True)
        orphans = merged[merged["_merge"] != "both"]
        results.append({
            "relation": f"{child_table} -> {parent_table} ({', '.join(join_keys)})",
            "orphan_count": int(len(orphans)),
            "status": "PASS" if orphans.empty else "FAIL",
        })
    return results


def determine_release_disposition(
    missing_schemas: dict,
    integrity_results: list[dict],
    scenario_audit: dict,
    pred_audit: dict,
    latency_report: dict,
    confirmed_risk_misses_250: pd.DataFrame,
    review_risk_misses_250: pd.DataFrame,
    network_violations: pd.DataFrame,
) -> tuple[str, list[str], list[str]]:
    """
    Evalúa los gates del ejercicio y determina la recomendación de liberación:
    - PAUSE / HOLD: Si falla algún gate crítico de calidad de datos, seguridad, latencia o red.
    - GATHER MORE EVIDENCE: Si pasan los gates confirmados pero hay casos ambiguos ('review')
      en escenarios de riesgo o pares faltantes significativos.
    - PROCEED: Si todos los gates pasan sin hallazgos críticos ni ambigüedades de riesgo.
    """
    blocking_reasons = []
    caution_items = []

    if missing_schemas:
        blocking_reasons.append(f"Esquemas incompletos detectados: {missing_schemas}")

    failed_fk = [r["relation"] for r in integrity_results if r["orphan_count"] > 0]
    if failed_fk:
        blocking_reasons.append(f"Llaves foráneas huérfanas en: {', '.join(failed_fk)}")

    for rule_name, df_err in scenario_audit.items():
        if not df_err.empty:
            blocking_reasons.append(f"Inconsistencia en scenario_catalog ({rule_name}): {len(df_err)} filas")

    if not pred_audit["conflicting_duplicates"].empty:
        blocking_reasons.append(
            f"Duplicados conflictivos en model_predictions ({len(pred_audit['conflicting_duplicates'])} filas) invalidan métricas"
        )

    lat_250 = latency_report.get("2.5.0", {})
    if not lat_250.get("passes_limit", False):
        blocking_reasons.append(
            f"Modelo 2.5.0 excede el límite p95 de 150 ms (observado: {lat_250.get('p95_ms')} ms)"
        )

    if not confirmed_risk_misses_250.empty:
        blocking_reasons.append(
            f"Modelo 2.5.0 falló en {len(confirmed_risk_misses_250)} casos prioritarios de riesgo confirmados"
        )

    if not network_violations.empty:
        blocking_reasons.append(
            f"Se detectaron {len(network_violations)} violaciones de tiempo en red (observed_gap_ms > expected_max_gap_ms)"
        )

    if not review_risk_misses_250.empty:
        caution_items.append(
            f"Modelo 2.5.0 tiene {len(review_risk_misses_250)} falsos negativos en escenarios de riesgo marcados como 'review'"
        )

    if not pred_audit["missing_version_pairs"].empty:
        caution_items.append(
            f"{len(pred_audit['missing_version_pairs'])} capturas carecen de predicción emparejada entre 2.4.1 y 2.5.0"
        )

    if blocking_reasons:
        return "PAUSE / HOLD RELEASE", blocking_reasons, caution_items
    if caution_items:
        return "GATHER MORE EVIDENCE", blocking_reasons, caution_items
    return "PROCEED WITH RELEASE", blocking_reasons, caution_items


def run_pipeline(data_dir: Path, output_path: Path) -> int:
    datasets = load_datasets(data_dir)
    missing_schemas = validate_schemas(datasets)
    integrity_results = check_referential_integrity_summary(datasets)
    scenario_audit = audit_scenario_catalog(datasets["scenario_catalog"])
    pred_audit = audit_model_predictions(datasets["model_predictions"])

    valid_preds = pred_audit["valid_predictions_no_conflicts"]
    dual_report = build_dual_review_comparison(
        datasets["scenario_catalog"],
        datasets["fleet_runs"],
        valid_preds,
        paired_only=True,
    )

    latency_report = evaluate_p95_latency(valid_preds, threshold_ms=150.0)

    misses_by_model = {}
    for ver in ["2.4.1", "2.5.0"]:
        preds_v = valid_preds[valid_preds["model_version"].astype(str) == ver]
        misses = check_risk_priority_misses(datasets["scenario_catalog"], datasets["fleet_runs"], preds_v)
        misses_by_model[ver] = {
            "confirmed": misses[misses["annotation_status"].astype(str).str.lower() != "review"],
            "review": misses[misses["annotation_status"].astype(str).str.lower() == "review"],
        }

    net_violations = check_network_gaps(datasets["network_events"])
    context_summary = summarize_vehicle_context_signals(
        datasets["network_events"],
        datasets["fleet_runs"],
        datasets["ecu_manifest"],
        datasets["diagnostic_snapshots"],
    )

    disposition, blockers, cautions = determine_release_disposition(
        missing_schemas=missing_schemas,
        integrity_results=integrity_results,
        scenario_audit=scenario_audit,
        pred_audit=pred_audit,
        latency_report=latency_report,
        confirmed_risk_misses_250=misses_by_model["2.5.0"]["confirmed"],
        review_risk_misses_250=misses_by_model["2.5.0"]["review"],
        network_violations=net_violations,
    )

    # Construcción del reporte Markdown
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# Automotive AI & Vehicle Context — Validation Report",
        f"**Generated:** {timestamp} | **Data Source:** `{data_dir}`",
        "",
        f"## Executive Release Recommendation: `{disposition}`",
        "",
        "> **Scope Note:** p95 latency <= 150 ms",
        "",
    ]

    if blockers:
        lines.append("### Blocking Findings (Release Gates Failed)")
        for b in blockers:
            lines.append(f"- **[BLOCKER]** {b}")
        lines.append("")

    if cautions:
        lines.append("### Cautionary Findings (Manual Review / Evidence Needed)")
        for c in cautions:
            lines.append(f"- **[CAUTION]** {c}")
        lines.append("")

    lines.extend([
        "## 1. Data Trustworthiness & Quality Audit",
        "### Explicit Assumptions",
        "- Exact duplicate rows in `model_predictions.csv` are reported first and deduplicated (`keep='first'`) before computing exploratory metrics.",
        "- Conflicting duplicates (same `fleet_run_id` + `model_version` with divergent values) invalidate the affected keys and are excluded from clean metrics.",
        "- Missing version pairs (`2.4.1` vs `2.5.0`) are never imputed; comparative metrics are computed strictly over paired captures.",
        "- Labels with `annotation_status == 'review'` are excluded from primary metrics and reported separately in a sensitivity table.",
        "",
        "### Table Row Counts & Schema Check",
        "| Table | Rows | Missing Required Columns |",
        "| :--- | :---: | :--- |",
    ])
    for name in EXPECTED_SCHEMAS:
        missing_cols = ", ".join(missing_schemas.get(name, [])) or "None"
        lines.append(f"| `{name}.csv` | {len(datasets[name])} | {missing_cols} |")

    lines.extend([
        "",
        "### Referential Integrity (Join Keys)",
        "| Foreign Key Relation | Orphan Rows | Status |",
        "| :--- | :---: | :---: |",
    ])
    for r in integrity_results:
        lines.append(f"| `{r['relation']}` | {r['orphan_count']} | {r['status']} |")

    lines.extend([
        "",
        "### Prediction Edge Cases (`model_predictions.csv`)",
        f"- **Exact duplicate rows detected:** {len(pred_audit['exact_duplicates'])}",
        f"- **Conflicting duplicate rows detected:** {len(pred_audit['conflicting_duplicates'])}",
        f"- **Captures missing a paired model prediction (2.4.1 or 2.5.0):** {len(pred_audit['missing_version_pairs'])}",
        "",
        "## 2. Model Quality Comparison (`2.4.1` vs `2.5.0`)",
        f"- **Paired captures evaluated:** {dual_report['paired_runs_count']}",
        f"- **Rows excluded due to `annotation_status == 'review'` (primary view):** {dual_report['review_rows_excluded']}",
        "",
        "### Latency Gate (p95 <= 150.0 ms)",
    ])
    for ver, stats in latency_report.items():
        status_str = "PASS" if stats["passes_limit"] else "FAIL"
        p95_display = f"{stats['p95_ms']} ms" if stats["p95_ms"] is not None else "N/A (no usable samples)"
        lines.append(f"- **Model `{ver}`:** p95 = `{p95_display}` -> **{status_str}**")

    lines.extend([
        "",
        "### Primary Metrics — Excluding `annotation_status == 'review'` (Paired Captures)",
        dual_report["without_review"].to_markdown(index=False),
        "",
        "### Sensitivity Metrics — Including `annotation_status == 'review'` (Paired Captures)",
        dual_report["with_review"].to_markdown(index=False),
        "",
        "### Risk-Priority Missed Detections (`actual_pedestrian == 1` AND (`visibility == 'low'` OR `object_distance_m <= 20`m))",
    ])
    for ver in ["2.4.1", "2.5.0"]:
        conf_df = misses_by_model[ver]["confirmed"]
        rev_df = misses_by_model[ver]["review"]
        lines.append(f"- **Model `{ver}`:** `{len(conf_df)}` confirmed misses | `{len(rev_df)}` misses marked `review`")
        if not conf_df.empty:
            cols = [c for c in ["fleet_run_id", "scenario_id", "vehicle_variant", "visibility", "weather", "object_distance_m", "confidence"] if c in conf_df.columns]
            lines.extend(["", conf_df[cols].to_markdown(index=False), ""])

    lines.extend([
        "",
        "## 3. Vehicle Context & Network Timing Analysis",
        f"- **Total network timing violations (`observed_gap_ms > expected_max_gap_ms`):** {len(net_violations)}",
        "",
        "### Summary by Network / Channel / Service",
        context_summary["bus_summary"].to_markdown(index=False),
        "",
    ])

    if not context_summary["ecu_summary"].empty:
        lines.extend([
            "### Violations by Vehicle Variant & ECU Version",
            context_summary["ecu_summary"].to_markdown(index=False),
            "",
        ])

    if context_summary["signal_correlations"]:
        lines.append("### Diagnostic Signal Correlations (`is_gap_violation` vs Diagnostic State)")
        for col, ct in context_summary["signal_correlations"].items():
            lines.extend([f"#### Signal: `{col}`", ct.to_markdown(), ""])

    lines.extend([
        "### Observations vs. Hypotheses (No Causation Inferred from Correlation)",
        "- **Observations (Facts from Data):** Review the violation rates above across CAN/Ethernet channels, ECU versions, and diagnostic flags (`bus_off`, `link_state`, `packet_loss`, `service_state`, `time_sync`).",
        "- **Hypotheses to Investigate:** Correlated ECU releases or degraded time-sync/bus states may indicate scheduling contention, transceiver error bursts, or clock-sync drift under load, rather than a standalone perception model defect.",
        "- **Recommended Next Checks:** Capture synchronized bus traces (e.g., Vector CANoe/CANalyzer or PCAP/gPTP logs) on affected ECU variants, verify CPU/ISR load during high-traffic scenarios, and replay affected captures in SiL/HIL.",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Validation report written to: {output_path}")
    print(f"[DISPOSITION] {disposition}")
    return 1 if blockers else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Automotive AI & Vehicle Context QA Validation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing input CSV files.")
    parser.add_argument("--output", type=Path, default=Path("VALIDATION_REPORT.md"), help="Output Markdown report path.")
    args = parser.parse_args()

    exit_code = run_pipeline(args.data_dir, args.output)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()