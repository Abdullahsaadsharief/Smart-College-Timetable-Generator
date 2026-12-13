"""
evaluate_bbn.py — Held-Out Model Evaluation & 3-Mode Scheduling Comparison
Smart College Timetable Generator (CSP Backtracking + Data-Trained BBN)

Responsibilities:
1. Evaluates the Data-Trained BBN, Original Heuristic BBN, and Majority-Class
   Baseline on the exact same held-out testing partition (`data/processed/testing_data.csv`).
2. Strictly uses ONLY the four evidence variables
   (TimeOfDay, SessionType, GroupLoad, FacultyLoad) as prediction inputs —
   never passes StudentComfort, FacultyComfort, or SlotQuality as inputs.
3. Computes genuine classification & probabilistic calibration metrics in plain
   Python (no external ML packages required):
   - Accuracy, Precision, Recall, F1-score (at documented threshold 0.50, plus
     validation-tuned threshold evaluated separately without touching test data)
   - Confusion Matrix (TP, FP, TN, FN)
   - Brier Score
   - Log Loss (Binary Cross-Entropy)
   - ROC-AUC (exact Mann-Whitney U rank statistic with tie handling)
   - 10-bin Reliability / Calibration table + Expected Calibration Error (ECE)
4. Runs 3-mode timetable generation benchmarks (`csp_only`, `heuristic`, `trained`)
   on both `data/sample_data.json` and `data/demanding_sample_data.json`, reporting
   hard-constraint verification, observable schedule quality metrics (morning/midday/
   afternoon session counts, daily group & faculty workloads, search nodes, backtracks,
   runtime), and shared reference scores (avoiding cross-calibration apples-to-oranges claims).
5. Saves results to `models/evaluation_metrics.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from bbn import (
    BBN_MODE_CSP_ONLY,
    BBN_MODE_HEURISTIC,
    BBN_MODE_TRAINED,
    DEFAULT_EVALUATION_METRICS_PATH,
    DEFAULT_TRAINED_MODEL_PATH,
    BBNModel,
    evaluate_timetable_sessions,
    get_heuristic_bbn,
    load_trained_bbn,
    predict_slot_quality,
)
from data import DEFAULT_SAMPLE_DATA_PATH, load_data_from_json
from timetable_utils import run_scheduling_pipeline

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DEMANDING_DATA_PATH = PROJECT_ROOT / "data" / "demanding_sample_data.json"
DEFAULT_TRAIN_CSV = PROJECT_ROOT / "data" / "processed" / "training_data.csv"
DEFAULT_VAL_CSV = PROJECT_ROOT / "data" / "processed" / "validation_data.csv"
DEFAULT_TEST_CSV = PROJECT_ROOT / "data" / "processed" / "testing_data.csv"
DEFAULT_DATASET_META_PATH = PROJECT_ROOT / "data" / "dataset_metadata.json"

DEFAULT_CLASSIFICATION_THRESHOLD = 0.50


def load_csv_records(path: Union[str, Path]) -> List[Dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: '{csv_path}'")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


# ============================================================================
# Classification & Probabilistic Metrics (Pure Python)
# ============================================================================

def compute_roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> Optional[float]:
    """
    Computes exact ROC-AUC via the Mann-Whitney U rank statistic (handling ties
    with average ranks). Returns None if only a single class is present.
    """
    n_pos = sum(1 for y in y_true if y == 1)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    paired = sorted(zip(y_prob, y_true), key=lambda pair: pair[0])
    rank_sum_pos = 0.0
    idx = 0
    n = len(paired)
    while idx < n:
        end = idx + 1
        while end < n and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0  # 1-based average rank for ties
        pos_in_group = sum(1 for j in range(idx, end) if paired[j][1] == 1)
        rank_sum_pos += pos_in_group * avg_rank
        idx = end

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return round(u_stat / (n_pos * n_neg), 6)


def compute_calibration_bins(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    num_bins: int = 10,
) -> Tuple[List[Dict[str, Any]], float]:
    """
    Computes equal-width reliability calibration bins and Expected Calibration Error (ECE).
    """
    n = len(y_true)
    if n == 0:
        return [], 0.0

    bins: List[List[Tuple[int, float]]] = [[] for _ in range(num_bins)]
    for y, p in zip(y_true, y_prob):
        bin_idx = min(num_bins - 1, max(0, int(p * num_bins)))
        bins[bin_idx].append((y, p))

    results: List[Dict[str, Any]] = []
    ece = 0.0
    for i, items in enumerate(bins):
        lo = i / num_bins
        hi = (i + 1) / num_bins
        count = len(items)
        if count > 0:
            mean_pred = sum(p for _, p in items) / count
            emp_rate = sum(y for y, _ in items) / count
            gap = abs(mean_pred - emp_rate)
            ece += (count / n) * gap
            results.append(
                {
                    "bin_label": f"{lo:.1f}-{hi:.1f}",
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": count,
                    "mean_predicted_prob": round(mean_pred, 6),
                    "empirical_positive_rate": round(emp_rate, 6),
                    "abs_gap": round(gap, 6),
                }
            )
        else:
            results.append(
                {
                    "bin_label": f"{lo:.1f}-{hi:.1f}",
                    "bin_lower": round(lo, 2),
                    "bin_upper": round(hi, 2),
                    "count": 0,
                    "mean_predicted_prob": None,
                    "empirical_positive_rate": None,
                    "abs_gap": None,
                }
            )

    return results, round(ece, 6)


def compute_binary_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> Dict[str, Any]:
    """
    Computes Accuracy, Precision, Recall, F1, Confusion Matrix, Brier Score,
    Log Loss, ROC-AUC, and Probability Calibration metrics for positive class `good` (1).
    """
    n = len(y_true)
    if n == 0 or len(y_prob) != n:
        raise ValueError("y_true and y_prob must be non-empty sequences of identical length.")

    tp = fp = tn = fn = 0
    brier_sum = 0.0
    log_loss_sum = 0.0
    eps = 1e-15

    for y, p in zip(y_true, y_prob):
        p_clamped = min(1.0 - eps, max(eps, float(p)))
        pred = 1 if float(p) >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 0:
            tn += 1
        else:
            fn += 1

        brier_sum += (float(p) - y) ** 2
        log_loss_sum += -(y * math.log(p_clamped) + (1 - y) * math.log(1.0 - p_clamped))

    accuracy = (tp + tn) / n
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    brier = brier_sum / n
    log_loss = log_loss_sum / n
    roc_auc = compute_roc_auc(y_true, y_prob)
    cal_bins, ece = compute_calibration_bins(y_true, y_prob, num_bins=10)

    return {
        "n_samples": n,
        "positive_class": "good",
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "brier_score": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "roc_auc": roc_auc,
        "ece": ece,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "calibration_bins": cal_bins,
    }


def tune_threshold_on_validation(
    model: BBNModel,
    val_records: Sequence[Dict[str, str]],
) -> Tuple[float, Dict[str, Any]]:
    """
    Selects the classification threshold maximizing validation F1-score over
    a grid in [0.25, 0.75] using ONLY validation records (never test records).
    """
    y_val = [1 if r["SlotQuality"] == "good" else 0 for r in val_records]
    p_val = [
        predict_slot_quality(
            time_of_day=r["TimeOfDay"],
            session_type=r["SessionType"],
            group_load=r["GroupLoad"],
            faculty_load=r["FacultyLoad"],
            model=model,
        )
        for r in val_records
    ]

    best_t = DEFAULT_CLASSIFICATION_THRESHOLD
    best_metrics = compute_binary_metrics(y_val, p_val, threshold=best_t)
    for step in range(25, 76, 5):
        t = step / 100.0
        m = compute_binary_metrics(y_val, p_val, threshold=t)
        if m["f1_score"] > best_metrics["f1_score"] + 1e-9:
            best_t = t
            best_metrics = m
    return best_t, best_metrics


def evaluate_bbn_model(
    model: BBNModel,
    test_records: Sequence[Dict[str, str]],
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> Dict[str, Any]:
    """
    Evaluates a BBNModel on `test_records` using ONLY the 4 evidence columns:
    TimeOfDay, SessionType, GroupLoad, FacultyLoad.
    """
    y_true: List[int] = []
    y_prob: List[float] = []
    for row in test_records:
        # Strictly pass ONLY the four observable evidence variables
        p_good = predict_slot_quality(
            time_of_day=row["TimeOfDay"],
            session_type=row["SessionType"],
            group_load=row["GroupLoad"],
            faculty_load=row["FacultyLoad"],
            model=model,
        )
        y_prob.append(p_good)
        y_true.append(1 if row["SlotQuality"] == "good" else 0)

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    metrics["model_source"] = model.model_source
    metrics["model_version"] = model.model_version
    return metrics


def evaluate_majority_baseline(
    train_records: Sequence[Dict[str, str]],
    test_records: Sequence[Dict[str, str]],
    threshold: float = DEFAULT_CLASSIFICATION_THRESHOLD,
) -> Dict[str, Any]:
    """
    Simple majority-class baseline whose prior P(SlotQuality='good') is learned
    strictly from `train_records` and evaluated on `test_records`.
    """
    train_good = sum(1 for r in train_records if r["SlotQuality"] == "good")
    p_good_prior = train_good / max(1, len(train_records))
    majority_label = "good" if p_good_prior >= 0.5 else "poor"

    y_true = [1 if r["SlotQuality"] == "good" else 0 for r in test_records]
    y_prob = [p_good_prior] * len(test_records)

    metrics = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    metrics["model_source"] = "majority_baseline"
    metrics["majority_class"] = majority_label
    metrics["train_positive_rate"] = round(p_good_prior, 6)
    return metrics


# ============================================================================
# 3-Mode Timetable Scheduling Comparison (Shared Reference Metrics)
# ============================================================================

def _compute_schedule_observable_metrics(
    timetable: Sequence[Any],
    slots: Sequence[Dict[str, Any]],
    trained_model: BBNModel,
    heuristic_model: BBNModel,
) -> Dict[str, Any]:
    """
    Computes objective, model-independent workload/time metrics PLUS shared
    reference BBN scores under BOTH the Trained BBN and Heuristic BBN so all
    three scheduling modes are compared fairly on identical scales.
    """
    morning_sessions = 0
    midday_sessions = 0
    afternoon_sessions = 0
    group_day_periods: Dict[Tuple[str, str], int] = defaultdict(int)
    faculty_day_periods: Dict[Tuple[str, str], int] = defaultdict(int)

    for entry in timetable:
        periods = list(getattr(entry, "periods", None) or [getattr(entry, "period", 1)])
        day = str(getattr(entry, "day", ""))
        grp = str(getattr(entry, "student_group", ""))
        fac = str(getattr(entry, "faculty_id", ""))

        group_day_periods[(grp, day)] += len(periods)
        faculty_day_periods[(fac, day)] += len(periods)

        if any(p >= 4 for p in periods):
            afternoon_sessions += 1
        elif any(p == 3 for p in periods):
            midday_sessions += 1
        else:
            morning_sessions += 1

    grp_vals = list(group_day_periods.values()) or [0]
    fac_vals = list(faculty_day_periods.values()) or [0]

    tr_details, tr_avg = evaluate_timetable_sessions(timetable, slots, model=trained_model)
    he_details, he_avg = evaluate_timetable_sessions(timetable, slots, model=heuristic_model)

    tr_scores = [d["bbn_score"] for d in tr_details.values()] or [0.0]
    he_scores = [d["bbn_score"] for d in he_details.values()] or [0.0]

    return {
        "morning_sessions": morning_sessions,
        "midday_sessions": midday_sessions,
        "afternoon_sessions": afternoon_sessions,
        "max_group_daily_periods": max(grp_vals),
        "mean_group_daily_periods": round(sum(grp_vals) / len(grp_vals), 3),
        "max_faculty_daily_periods": max(fac_vals),
        "mean_faculty_daily_periods": round(sum(fac_vals) / len(fac_vals), 3),
        "shared_trained_ref_avg_score": round(tr_avg, 4),
        "shared_trained_ref_min_score": round(min(tr_scores), 4),
        "shared_heuristic_ref_avg_score": round(he_avg, 4),
        "shared_heuristic_ref_min_score": round(min(he_scores), 4),
    }


def compare_scheduling_modes(
    raw_data: Dict[str, Any],
    dataset_label: str,
    trained_model: Optional[BBNModel] = None,
    model_path: Union[str, Path] = DEFAULT_TRAINED_MODEL_PATH,
    max_nodes: int = 50_000,
    enable_forward_checking: bool = True,
) -> Dict[str, Any]:
    """
    Runs all three explicit scheduling modes (`csp_only`, `heuristic`, `trained`)
    on `raw_data` and returns comparable hard-constraint, workload, runtime, and
    shared-reference quality metrics.
    """
    active_trained = trained_model if trained_model is not None else load_trained_bbn(model_path)
    heuristic_model = get_heuristic_bbn()

    mode_results: Dict[str, Any] = {}
    for mode in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
        outcome = run_scheduling_pipeline(
            raw_data=raw_data,
            max_nodes=max_nodes,
            enable_forward_checking=enable_forward_checking,
            bbn_mode=mode,
            model_path=model_path,
        )
        res = outcome.schedule_result
        audit = outcome.timetable_audit_report
        slots = (outcome.prepared_data or {}).get("slots") or []
        tasks_total = res.statistics.tasks_count if res else 0
        scheduled = len(res.timetable) if (res and res.success) else 0

        record: Dict[str, Any] = {
            "mode": mode,
            "is_valid_and_successful": outcome.is_valid_and_successful,
            "status_code": outcome.status_code,
            "hard_constraint_violations": len(audit.issues) if audit is not None else -1,
            "scheduled_sessions": scheduled,
            "required_sessions": tasks_total,
            "unscheduled_sessions": max(0, tasks_total - scheduled),
            "nodes_explored": res.statistics.nodes_explored if res else 0,
            "candidates_tested": res.statistics.candidates_tested if res else 0,
            "backtracks": res.statistics.backtracks if res else 0,
            "forward_check_prunings": res.statistics.forward_check_prunings if res else 0,
            "execution_time_ms": round(res.statistics.execution_time_ms, 3) if res else 0.0,
        }
        if outcome.is_valid_and_successful and res is not None:
            record.update(
                _compute_schedule_observable_metrics(
                    res.timetable,
                    slots,
                    trained_model=active_trained,
                    heuristic_model=heuristic_model,
                )
            )
        mode_results[mode] = record

    return {
        "dataset_label": dataset_label,
        "reference_scoring_note": (
            "All three schedules are evaluated under BOTH shared reference models "
            "(Trained BBN and Heuristic BBN) plus model-independent workload/time-of-day counts "
            "to avoid invalid cross-calibration comparisons."
        ),
        "modes": mode_results,
    }


def evaluate_all_models(
    train_path: Union[str, Path] = DEFAULT_TRAIN_CSV,
    val_path: Optional[Union[str, Path]] = DEFAULT_VAL_CSV,
    test_path: Union[str, Path] = DEFAULT_TEST_CSV,
    model_path: Union[str, Path] = DEFAULT_TRAINED_MODEL_PATH,
    dataset_metadata_path: Optional[Union[str, Path]] = DEFAULT_DATASET_META_PATH,
    output_path: Optional[Union[str, Path]] = DEFAULT_EVALUATION_METRICS_PATH,
    include_scheduling_benchmarks: bool = True,
) -> Dict[str, Any]:
    """
    Runs complete held-out evaluation for Majority Baseline, Original Heuristic BBN,
    and Data-Trained BBN, plus optional 3-mode timetable scheduling comparisons.
    """
    train_records = load_csv_records(train_path)
    test_records = load_csv_records(test_path)
    val_records = load_csv_records(val_path) if (val_path and Path(val_path).exists()) else []

    trained_model = load_trained_bbn(model_path=model_path)
    heuristic_model = get_heuristic_bbn()

    dataset_classification = str(
        trained_model.metadata.get("dataset_classification", "unknown")
    )
    if dataset_metadata_path and Path(dataset_metadata_path).exists():
        ds_meta = json.loads(Path(dataset_metadata_path).read_text(encoding="utf-8"))
        dataset_classification = str(ds_meta.get("dataset_classification", dataset_classification))

    majority_metrics = evaluate_majority_baseline(
        train_records, test_records, threshold=DEFAULT_CLASSIFICATION_THRESHOLD
    )
    heuristic_metrics = evaluate_bbn_model(
        heuristic_model, test_records, threshold=DEFAULT_CLASSIFICATION_THRESHOLD
    )
    trained_metrics = evaluate_bbn_model(
        trained_model, test_records, threshold=DEFAULT_CLASSIFICATION_THRESHOLD
    )

    val_threshold_info: Dict[str, Any] = {}
    if val_records:
        tuned_t, val_tuned_metrics = tune_threshold_on_validation(trained_model, val_records)
        test_at_tuned_t = evaluate_bbn_model(trained_model, test_records, threshold=tuned_t)
        val_threshold_info = {
            "tuned_threshold_on_validation": tuned_t,
            "validation_f1_at_tuned_threshold": val_tuned_metrics["f1_score"],
            "validation_accuracy_at_tuned_threshold": val_tuned_metrics["accuracy"],
            "test_metrics_at_validation_tuned_threshold": {
                "threshold": test_at_tuned_t["threshold"],
                "accuracy": test_at_tuned_t["accuracy"],
                "precision": test_at_tuned_t["precision"],
                "recall": test_at_tuned_t["recall"],
                "f1_score": test_at_tuned_t["f1_score"],
                "confusion_matrix": test_at_tuned_t["confusion_matrix"],
            },
        }

    scheduling_comparisons: Dict[str, Any] = {}
    if include_scheduling_benchmarks:
        if DEFAULT_SAMPLE_DATA_PATH.exists():
            scheduling_comparisons["sample_data"] = compare_scheduling_modes(
                load_data_from_json(DEFAULT_SAMPLE_DATA_PATH),
                dataset_label="Default CSE Sem 3 Dataset (data/sample_data.json — 12 sessions, 3 days)",
                trained_model=trained_model,
                model_path=model_path,
            )
        if DEFAULT_DEMANDING_DATA_PATH.exists():
            scheduling_comparisons["demanding_sample_data"] = compare_scheduling_modes(
                load_data_from_json(DEFAULT_DEMANDING_DATA_PATH),
                dataset_label="Extended CSE Sem 5 Dataset (data/demanding_sample_data.json — 35 sessions, 4 days, 3 sections)",
                trained_model=trained_model,
                model_path=model_path,
            )

    evaluation_report: Dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_classification": dataset_classification,
        "is_synthetic_evaluation": dataset_classification == "synthetic",
        "evaluation_notice": (
            "SYNTHETIC EVALUATION NOTICE: These metrics measure held-out predictive performance "
            "on simulated scheduling preference observations, NOT verified real-world student or "
            "faculty survey data."
            if dataset_classification == "synthetic"
            else "Evaluated on held-out test records."
        ),
        "inference_inputs_used": ["TimeOfDay", "SessionType", "GroupLoad", "FacultyLoad"],
        "hidden_nodes_marginalized": ["StudentComfort", "FacultyComfort"],
        "target_variable": "SlotQuality",
        "default_classification_threshold": DEFAULT_CLASSIFICATION_THRESHOLD,
        "split_sizes": {
            "training": len(train_records),
            "validation": len(val_records),
            "testing": len(test_records),
        },
        "models": {
            "majority_baseline": majority_metrics,
            "heuristic_bbn": heuristic_metrics,
            "trained_bbn": trained_metrics,
        },
        "validation_threshold_analysis": val_threshold_info,
        "scheduling_comparisons": scheduling_comparisons,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(evaluation_report, indent=2), encoding="utf-8")

    return evaluation_report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained BBN on held-out test records and compare scheduling modes."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_TRAINED_MODEL_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_EVALUATION_METRICS_PATH)
    parser.add_argument("--skip-scheduling", action="store_true", help="Skip timetable scheduling benchmarks.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = evaluate_all_models(
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        model_path=args.model_path,
        output_path=args.output_path,
        include_scheduling_benchmarks=not args.skip_scheduling,
    )

    print("=" * 76)
    print(f"BBN HELD-OUT TEST EVALUATION (Dataset: {report['dataset_classification'].upper()})")
    print("=" * 76)
    print(
        f"Test Records: {report['split_sizes']['testing']:,} | "
        f"Threshold: {report['default_classification_threshold']:.2f} | "
        f"Inputs: {', '.join(report['inference_inputs_used'])}"
    )
    print("-" * 76)
    print(f"{'Model':<22} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Brier':>8} {'LogLoss':>8} {'AUC':>8} {'ECE':>8}")
    for name in ("majority_baseline", "heuristic_bbn", "trained_bbn"):
        m = report["models"][name]
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "   N/A"
        print(
            f"{name:<22} {m['accuracy']:>8.4f} {m['precision']:>8.4f} {m['recall']:>8.4f} "
            f"{m['f1_score']:>8.4f} {m['brier_score']:>8.4f} {m['log_loss']:>8.4f} "
            f"{auc_str:>8} {m['ece']:>8.4f}"
        )
    print("-" * 76)
    cm = report["models"]["trained_bbn"]["confusion_matrix"]
    print(f"Trained BBN Confusion Matrix: TP={cm['tp']}  FP={cm['fp']}  TN={cm['tn']}  FN={cm['fn']}")

    for key, comp in report.get("scheduling_comparisons", {}).items():
        print(f"\nScheduling Comparison — {comp['dataset_label']}")
        print(f"{'Mode':<14} {'Valid':>6} {'Confl':>6} {'P4(Aft)':>8} {'Morn':>6} {'TrRefAvg':>9} {'HeRefAvg':>9} {'Nodes':>6} {'BT':>4} {'Time(ms)':>9}")
        for mname in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
            r = comp["modes"][mname]
            print(
                f"{mname:<14} {str(r['is_valid_and_successful']):>6} {r['hard_constraint_violations']:>6} "
                f"{r.get('afternoon_sessions', 0):>8} {r.get('morning_sessions', 0):>6} "
                f"{r.get('shared_trained_ref_avg_score', 0.0):>9.4f} "
                f"{r.get('shared_heuristic_ref_avg_score', 0.0):>9.4f} "
                f"{r['nodes_explored']:>6} {r['backtracks']:>4} {r['execution_time_ms']:>9.2f}"
            )
    print(f"\nSaved evaluation metrics to: {args.output_path}")


if __name__ == "__main__":
    main()
