# Automotive AI & Vehicle Context — Validation Report
**Generated:** 2026-11-23 02:10:47 UTC | **Data Source:** `data`

## Executive Release Recommendation: `PAUSE / HOLD RELEASE`

> **Scope Note:** p95 latency <= 150 ms

### Blocking Findings (Release Gates Failed)
- **[BLOCKER]** Modelo 2.5.0 excede el límite p95 de 150 ms (observado: 161.0 ms)
- **[BLOCKER]** Modelo 2.5.0 falló en 23 casos prioritarios de riesgo confirmados
- **[BLOCKER]** Se detectaron 65 violaciones de tiempo en red (observed_gap_ms > expected_max_gap_ms)

### Cautionary Findings (Manual Review / Evidence Needed)
- **[CAUTION]** 1 capturas carecen de predicción emparejada entre 2.4.1 y 2.5.0

## 1. Data Trustworthiness & Quality Audit
### Explicit Assumptions
- Exact duplicate rows in `model_predictions.csv` are reported first and deduplicated (`keep='first'`) before computing exploratory metrics.
- Conflicting duplicates (same `fleet_run_id` + `model_version` with divergent values) invalidate the affected keys and are excluded from clean metrics.
- Missing version pairs (`2.4.1` vs `2.5.0`) are never imputed; comparative metrics are computed strictly over paired captures.
- Labels with `annotation_status == 'review'` are excluded from primary metrics and reported separately in a sensitivity table.

### Table Row Counts & Schema Check
| Table | Rows | Missing Required Columns |
| :--- | :---: | :--- |
| `scenario_catalog.csv` | 120 | None |
| `fleet_runs.csv` | 240 | None |
| `model_predictions.csv` | 480 | None |
| `network_events.csv` | 480 | None |
| `ecu_manifest.csv` | 4 | None |
| `diagnostic_snapshots.csv` | 480 | None |

### Referential Integrity (Join Keys)
| Foreign Key Relation | Orphan Rows | Status |
| :--- | :---: | :---: |
| `fleet_runs -> scenario_catalog (scenario_id)` | 0 | PASS |
| `model_predictions -> fleet_runs (fleet_run_id)` | 0 | PASS |
| `diagnostic_snapshots -> ecu_manifest (vehicle_variant, ecu)` | 0 | PASS |
| `diagnostic_snapshots -> fleet_runs (fleet_run_id)` | 0 | PASS |
| `network_events -> fleet_runs (fleet_run_id)` | 0 | PASS |

### Prediction Edge Cases (`model_predictions.csv`)
- **Exact duplicate rows detected:** 2
- **Conflicting duplicate rows detected:** 0
- **Captures missing a paired model prediction (2.4.1 or 2.5.0):** 1

## 2. Model Quality Comparison (`2.4.1` vs `2.5.0`)
- **Paired captures evaluated:** 239
- **Rows excluded due to `annotation_status == 'review'` (primary view):** 24

### Latency Gate (p95 <= 150.0 ms)
- **Model `2.4.1`:** p95 = `126.05 ms` -> **PASS**
- **Model `2.5.0`:** p95 = `161.0 ms` -> **FAIL**

### Primary Metrics — Excluding `annotation_status == 'review'` (Paired Captures)
| review_mode   | paired_only   | slice_type      | slice_value   | model_version   |   count |   tp |   fp |   tn |   fn |   precision |   recall |    fnr |   p95_latency_ms |
|:--------------|:--------------|:----------------|:--------------|:----------------|--------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------------:|
| excluded      | True          | OVERALL         | ALL           | 2.4.1           |     227 |  125 |    4 |   88 |   10 |      0.969  |   0.9259 | 0.0741 |           126.7  |
| excluded      | True          | OVERALL         | ALL           | 2.5.0           |     227 |  112 |   16 |   76 |   23 |      0.875  |   0.8296 | 0.1704 |           161    |
| excluded      | True          | vehicle_variant | A             | 2.4.1           |     114 |   63 |    2 |   44 |    5 |      0.9692 |   0.9265 | 0.0735 |           126.35 |
| excluded      | True          | vehicle_variant | B             | 2.4.1           |     113 |   62 |    2 |   44 |    5 |      0.9688 |   0.9254 | 0.0746 |           126.4  |
| excluded      | True          | vehicle_variant | A             | 2.5.0           |     114 |   64 |    8 |   38 |    4 |      0.8889 |   0.9412 | 0.0588 |           161    |
| excluded      | True          | vehicle_variant | B             | 2.5.0           |     113 |   48 |    8 |   38 |   19 |      0.8571 |   0.7164 | 0.2836 |           161    |
| excluded      | True          | visibility      | high          | 2.4.1           |      39 |   23 |    4 |   12 |    0 |      0.8519 |   1      | 0      |           123    |
| excluded      | True          | visibility      | low           | 2.4.1           |      94 |   48 |    0 |   40 |    6 |      1      |   0.8889 | 0.1111 |           127    |
| excluded      | True          | visibility      | medium        | 2.4.1           |      94 |   54 |    0 |   36 |    4 |      1      |   0.931  | 0.069  |           126    |
| excluded      | True          | visibility      | high          | 2.5.0           |      39 |   23 |    0 |   16 |    0 |      1      |   1      | 0      |           161    |
| excluded      | True          | visibility      | low           | 2.5.0           |      94 |   37 |   12 |   28 |   17 |      0.7551 |   0.6852 | 0.3148 |           161    |
| excluded      | True          | visibility      | medium        | 2.5.0           |      94 |   52 |    4 |   32 |    6 |      0.9286 |   0.8966 | 0.1034 |           161    |
| excluded      | True          | weather         | dry           | 2.4.1           |      57 |   31 |    4 |   20 |    2 |      0.8857 |   0.9394 | 0.0606 |           128    |
| excluded      | True          | weather         | fog           | 2.4.1           |      56 |   26 |    0 |   24 |    6 |      1      |   0.8125 | 0.1875 |           129    |
| excluded      | True          | weather         | rain          | 2.4.1           |      56 |   34 |    0 |   22 |    0 |      1      |   1      | 0      |           126    |
| excluded      | True          | weather         | wet           | 2.4.1           |      58 |   34 |    0 |   22 |    2 |      1      |   0.9444 | 0.0556 |           120    |
| excluded      | True          | weather         | dry           | 2.5.0           |      57 |   32 |    2 |   22 |    1 |      0.9412 |   0.9697 | 0.0303 |           161    |
| excluded      | True          | weather         | fog           | 2.5.0           |      56 |   24 |   10 |   14 |    8 |      0.7059 |   0.75   | 0.25   |           161    |
| excluded      | True          | weather         | rain          | 2.5.0           |      56 |   26 |    2 |   20 |    8 |      0.9286 |   0.7647 | 0.2353 |           161    |
| excluded      | True          | weather         | wet           | 2.5.0           |      58 |   30 |    2 |   20 |    6 |      0.9375 |   0.8333 | 0.1667 |           161    |

### Sensitivity Metrics — Including `annotation_status == 'review'` (Paired Captures)
| review_mode   | paired_only   | slice_type      | slice_value   | model_version   |   count |   tp |   fp |   tn |   fn |   precision |   recall |    fnr |   p95_latency_ms |
|:--------------|:--------------|:----------------|:--------------|:----------------|--------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-----------------:|
| included      | True          | OVERALL         | ALL           | 2.4.1           |     239 |  133 |    4 |   92 |   10 |      0.9708 |   0.9301 | 0.0699 |           126.1  |
| included      | True          | OVERALL         | ALL           | 2.5.0           |     239 |  120 |   16 |   80 |   23 |      0.8824 |   0.8392 | 0.1608 |           161    |
| included      | True          | vehicle_variant | A             | 2.4.1           |     120 |   67 |    2 |   46 |    5 |      0.971  |   0.9306 | 0.0694 |           126.05 |
| included      | True          | vehicle_variant | B             | 2.4.1           |     119 |   66 |    2 |   46 |    5 |      0.9706 |   0.9296 | 0.0704 |           126.1  |
| included      | True          | vehicle_variant | A             | 2.5.0           |     120 |   68 |    8 |   40 |    4 |      0.8947 |   0.9444 | 0.0556 |           161    |
| included      | True          | vehicle_variant | B             | 2.5.0           |     119 |   52 |    8 |   40 |   19 |      0.8667 |   0.7324 | 0.2676 |           161    |
| included      | True          | visibility      | high          | 2.4.1           |      39 |   23 |    4 |   12 |    0 |      0.8519 |   1      | 0      |           123    |
| included      | True          | visibility      | low           | 2.4.1           |     100 |   54 |    0 |   40 |    6 |      1      |   0.9    | 0.1    |           127    |
| included      | True          | visibility      | medium        | 2.4.1           |     100 |   56 |    0 |   40 |    4 |      1      |   0.9333 | 0.0667 |           126    |
| included      | True          | visibility      | high          | 2.5.0           |      39 |   23 |    0 |   16 |    0 |      1      |   1      | 0      |           161    |
| included      | True          | visibility      | low           | 2.5.0           |     100 |   43 |   12 |   28 |   17 |      0.7818 |   0.7167 | 0.2833 |           161    |
| included      | True          | visibility      | medium        | 2.5.0           |     100 |   54 |    4 |   36 |    6 |      0.931  |   0.9    | 0.1    |           161    |
| included      | True          | weather         | dry           | 2.4.1           |      59 |   33 |    4 |   20 |    2 |      0.8919 |   0.9429 | 0.0571 |           128    |
| included      | True          | weather         | fog           | 2.4.1           |      60 |   30 |    0 |   24 |    6 |      1      |   0.8333 | 0.1667 |           129    |
| included      | True          | weather         | rain          | 2.4.1           |      60 |   36 |    0 |   24 |    0 |      1      |   1      | 0      |           126    |
| included      | True          | weather         | wet           | 2.4.1           |      60 |   34 |    0 |   24 |    2 |      1      |   0.9444 | 0.0556 |           125    |
| included      | True          | weather         | dry           | 2.5.0           |      59 |   34 |    2 |   22 |    1 |      0.9444 |   0.9714 | 0.0286 |           161    |
| included      | True          | weather         | fog           | 2.5.0           |      60 |   28 |   10 |   14 |    8 |      0.7368 |   0.7778 | 0.2222 |           161    |
| included      | True          | weather         | rain          | 2.5.0           |      60 |   28 |    2 |   22 |    8 |      0.9333 |   0.7778 | 0.2222 |           161    |
| included      | True          | weather         | wet           | 2.5.0           |      60 |   30 |    2 |   22 |    6 |      0.9375 |   0.8333 | 0.1667 |           161    |

### Risk-Priority Missed Detections (`actual_pedestrian == 1` AND (`visibility == 'low'` OR `object_distance_m <= 20`m))
- **Model `2.4.1`:** `10` confirmed misses | `0` misses marked `review`

| fleet_run_id   | scenario_id   | vehicle_variant   | visibility   | weather   |   object_distance_m |   confidence |
|:---------------|:--------------|:------------------|:-------------|:----------|--------------------:|-------------:|
| FR-A-023       | SC023         | A                 | medium       | wet       |                  11 |         0.5  |
| FR-B-023       | SC023         | B                 | medium       | wet       |                  11 |         0.5  |
| FR-A-062       | SC062         | A                 | medium       | dry       |                   6 |         0.45 |
| FR-B-062       | SC062         | B                 | medium       | dry       |                   6 |         0.45 |
| FR-A-069       | SC069         | A                 | low          | fog       |                  21 |         0.55 |
| FR-B-069       | SC069         | B                 | low          | fog       |                  21 |         0.55 |
| FR-A-092       | SC092         | A                 | low          | fog       |                  26 |         0.45 |
| FR-B-092       | SC092         | B                 | low          | fog       |                  26 |         0.45 |
| FR-A-093       | SC093         | A                 | low          | fog       |                  37 |         0.5  |
| FR-B-093       | SC093         | B                 | low          | fog       |                  37 |         0.5  |

- **Model `2.5.0`:** `23` confirmed misses | `0` misses marked `review`

| fleet_run_id   | scenario_id   | vehicle_variant   | visibility   | weather   |   object_distance_m |   confidence |
|:---------------|:--------------|:------------------|:-------------|:----------|--------------------:|-------------:|
| FR-B-008       | SC008         | B                 | low          | fog       |                  32 |         0.57 |
| FR-B-012       | SC012         | B                 | low          | wet       |                  14 |         0.52 |
| FR-B-017       | SC017         | B                 | medium       | rain      |                   7 |         0.52 |
| FR-B-018       | SC018         | B                 | low          | rain      |                  18 |         0.57 |
| FR-B-032       | SC032         | B                 | low          | fog       |                  48 |         0.52 |
| FR-B-034       | SC034         | B                 | medium       | wet       |                   8 |         0.37 |
| FR-B-042       | SC042         | B                 | low          | rain      |                  34 |         0.52 |
| FR-B-048       | SC048         | B                 | low          | wet       |                  38 |         0.57 |
| FR-A-052       | SC052         | A                 | medium       | rain      |                  20 |         0.52 |
| FR-B-052       | SC052         | B                 | medium       | rain      |                  20 |         0.52 |
| FR-B-062       | SC062         | B                 | medium       | dry       |                   6 |         0.52 |
| FR-B-068       | SC068         | B                 | low          | fog       |                  10 |         0.57 |
| FR-B-072       | SC072         | B                 | low          | wet       |                  54 |         0.52 |
| FR-A-078       | SC078         | A                 | low          | rain      |                  58 |         0.57 |
| FR-B-078       | SC078         | B                 | low          | rain      |                  58 |         0.57 |
| FR-B-092       | SC092         | B                 | low          | fog       |                  26 |         0.52 |
| FR-B-102       | SC102         | B                 | low          | rain      |                  12 |         0.52 |
| FR-A-104       | SC104         | A                 | low          | fog       |                  34 |         0.37 |
| FR-B-104       | SC104         | B                 | low          | fog       |                  34 |         0.37 |
| FR-B-108       | SC108         | B                 | low          | wet       |                  16 |         0.57 |
| FR-A-117       | SC117         | A                 | low          | fog       |                  53 |         0.52 |
| FR-B-117       | SC117         | B                 | low          | fog       |                  53 |         0.52 |
| FR-B-119       | SC119         | B                 | medium       | wet       |                  13 |         0.37 |


## 3. Vehicle Context & Network Timing Analysis
- **Total network timing violations (`observed_gap_ms > expected_max_gap_ms`):** 65

### Summary by Network / Channel / Service
| network   | channel   | signal_or_service            |   total_events |   gap_violations |   max_observed_gap_ms |   max_expected_gap_ms |   violation_rate |
|:----------|:----------|:-----------------------------|---------------:|-----------------:|----------------------:|----------------------:|-----------------:|
| CAN       | CAN-1     | 0x180 VehicleSpeed           |            480 |               72 |                   300 |                    20 |           0.15   |
| Ethernet  | ETH-1     | VehicleContext SOME/IP event |            480 |               58 |                   512 |                   100 |           0.1208 |

### Violations by Vehicle Variant & ECU Version
| vehicle_variant   | ecu             | software_version   |   total_events |   gap_violations |   violation_rate |
|:------------------|:----------------|:-------------------|---------------:|-----------------:|-----------------:|
| B                 | Perception ECU  | 4.8.2              |            240 |               65 |           0.2708 |
| B                 | Central Gateway | 7.3.0              |            240 |               65 |           0.2708 |
| A                 | Perception ECU  | 4.8.1              |            240 |                0 |           0      |
| A                 | Central Gateway | 7.2.5              |            240 |                0 |           0      |

### Diagnostic Signal Correlations (`is_gap_violation` vs Diagnostic State)
#### Signal: `signal_or_service`
| is_gap_violation   |   0x180 VehicleSpeed |   VehicleContext SOME/IP event |
|:-------------------|---------------------:|-------------------------------:|
| False              |                  408 |                            422 |
| True               |                   72 |                             58 |

#### Signal: `counter_gap`
| is_gap_violation   |   0 |   8 |   9 |   10 |   12 |   13 |   14 |
|:-------------------|----:|----:|----:|-----:|-----:|-----:|-----:|
| False              | 830 |   0 |   0 |    0 |    0 |    0 |    0 |
| True               |  58 |  16 |   8 |   16 |    8 |   16 |    8 |

#### Signal: `error_frames`
| is_gap_violation   |   0 |   4 |
|:-------------------|----:|----:|
| False              | 826 |   4 |
| True               | 130 |   0 |

#### Signal: `bus_off`
| is_gap_violation   |   0 |   1 |
|:-------------------|----:|----:|
| False              | 830 |   0 |
| True               | 122 |   8 |

#### Signal: `link_state`
| is_gap_violation   |   not_applicable |   up |
|:-------------------|-----------------:|-----:|
| False              |              408 |  422 |
| True               |               72 |   58 |

#### Signal: `packet_loss_pct`
| is_gap_violation   |   0.0 |   0.2 |   not_applicable |
|:-------------------|------:|------:|-----------------:|
| False              |   422 |     0 |              408 |
| True               |     0 |    58 |               72 |

#### Signal: `time_sync_offset_ms`
| is_gap_violation   |   0 |   1 |   2 |   3 |   4 |   37 |   40 |   43 |   46 |   49 |   50 |   52 |   53 |   54 |
|:-------------------|----:|----:|----:|----:|----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|-----:|
| False              |  72 |  94 | 500 |  72 |  92 |    0 |    0 |    0 |    0 |    0 |    0 |    0 |    0 |    0 |
| True               |   0 |   0 |  72 |   0 |   0 |    2 |   12 |   12 |    2 |    2 |   12 |    2 |   12 |    2 |

#### Signal: `service_state`
| is_gap_violation   |   active |   delayed |
|:-------------------|---------:|----------:|
| False              |      830 |         0 |
| True               |        0 |       130 |

### Observations vs. Hypotheses (No Causation Inferred from Correlation)
- **Observations (Facts from Data):** Review the violation rates above across CAN/Ethernet channels, ECU versions, and diagnostic flags (`bus_off`, `link_state`, `packet_loss`, `service_state`, `time_sync`).
- **Hypotheses to Investigate:** Correlated ECU releases or degraded time-sync/bus states may indicate scheduling contention, transceiver error bursts, or clock-sync drift under load, rather than a standalone perception model defect.
- **Recommended Next Checks:** Capture synchronized bus traces (e.g., Vector CANoe/CANalyzer or PCAP/gPTP logs) on affected ECU variants, verify CPU/ISR load during high-traffic scenarios, and replay affected captures in SiL/HIL.