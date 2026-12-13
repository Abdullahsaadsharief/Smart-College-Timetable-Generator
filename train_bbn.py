"""
train_bbn.py — Data-Driven Parameter Learning Pipeline for the 7-Node BBN
Smart College Timetable Generator (CSP Backtracking + Data-Trained BBN)

Implements:
1. Strict dataset schema, category, missing-value, duplicate-ID, class-balance,
   parent-state coverage, and zero-leakage split validation.
2. Minimum 10,000 valid training record enforcement (`--min-train-size 10000`) —
   refuses to mark a model trained or save an artifact if fewer valid training
   records are supplied.
3. Parameter Learning over the existing 7-node BBN structure (25 CPT rows):
   - Frequency-based Maximum Likelihood Estimation (`alpha = 0.0`):
       P(X = x | Parents = u) = Count(X = x, Parents = u) / Count(Parents = u)
   - Add-Alpha / Laplace-Smoothed Estimator (`alpha > 0`, default `alpha = 1.0`):
       P(X = x | Parents = u) = (Count(X = x, Parents = u) + alpha) / (Count(Parents = u) + alpha * K)
     Note: Add-alpha smoothing is a regularized/smoothed estimator rather than
     ordinary unsmoothed MLE, preventing zero probabilities on rare parent states.
   - Optional Latent-Variable Expectation-Maximization (`--algorithm em`):
     Supports datasets where `StudentComfort` and `FacultyComfort` are unobserved,
     with reproducible multi-restart initialization and log-likelihood tracking.
4. Saves:
   - `models/trained_bbn.json`
   - `models/training_metadata.json`
   - `models/evaluation_metrics.json` (via `evaluate_bbn.py`)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from bbn import (
    BBN_EDGES,
    BBN_MODE_TRAINED,
    BBN_STRUCTURE,
    COMFORT_STATES,
    DEFAULT_MODELS_DIR,
    LOAD_STATES,
    MIN_REQUIRED_TRAINING_RECORDS,
    SESSION_TYPE_STATES,
    SLOT_QUALITY_STATES,
    TIME_OF_DAY_STATES,
    BBNModel,
    clear_trained_bbn_cache,
    validate_cpt_bundle,
)
from evaluate_bbn import evaluate_all_models, load_csv_records
from scripts.generate_training_data import (
    REQUIRED_BBN_COLUMNS,
    VALID_VALUES_BY_COLUMN,
    grouped_train_val_test_split,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "training_data.csv"
DEFAULT_VAL_PATH = PROJECT_ROOT / "data" / "processed" / "validation_data.csv"
DEFAULT_TEST_PATH = PROJECT_ROOT / "data" / "processed" / "testing_data.csv"
DEFAULT_DATASET_META_PATH = PROJECT_ROOT / "data" / "dataset_metadata.json"

MODEL_VERSION = "2.0.0-trained"


class DatasetValidationError(ValueError):
    """Raised when training/validation/testing datasets fail integrity or leakage checks."""


@dataclass
class DatasetValidationSummary:
    is_valid: bool
    record_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    class_distributions: Dict[str, Dict[str, int]] = field(default_factory=dict)
    missing_parent_states: Dict[str, List[str]] = field(default_factory=dict)
    evidence_cells_covered: int = 0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================
# Dataset Validation & Leakage Detection
# ============================================================================

def validate_dataset_records(
    records: Sequence[Dict[str, Any]],
    require_hidden_columns: bool = True,
    dataset_label: str = "dataset",
) -> DatasetValidationSummary:
    """
    Validates schema, missing values, valid categorical levels, dtypes,
    duplicate `record_id` values, class imbalance, and parent-state coverage.
    Repeated categorical 7-tuples are allowed (independent observations).
    """
    errors: List[str] = []
    warnings_list: List[str] = []

    if not records:
        return DatasetValidationSummary(
            is_valid=False,
            record_count=0,
            errors=[f"{dataset_label} is empty (0 records)."],
        )

    required_cols = (
        list(REQUIRED_BBN_COLUMNS)
        if require_hidden_columns
        else ["TimeOfDay", "SessionType", "GroupLoad", "FacultyLoad", "SlotQuality"]
    )

    first_keys = set(records[0].keys())
    missing_cols = [c for c in required_cols if c not in first_keys]
    if missing_cols:
        return DatasetValidationSummary(
            is_valid=False,
            record_count=len(records),
            errors=[f"{dataset_label} is missing required columns: {missing_cols}"],
        )

    seen_record_ids = set()
    dup_ids = 0
    missing_val_rows = 0
    invalid_cat_errors = 0
    bad_type_errors = 0

    col_counters: Dict[str, Counter] = {c: Counter() for c in required_cols}
    sc_parents_seen = set()
    fc_parents_seen = set()
    sq_parents_seen = set()
    evidence_cells_seen = set()

    for idx, row in enumerate(records, start=1):
        if "record_id" in row and row["record_id"] not in (None, ""):
            rid = str(row["record_id"]).strip()
            if rid in seen_record_ids:
                dup_ids += 1
            else:
                seen_record_ids.add(rid)

        row_missing = False
        row_invalid = False
        for col in required_cols:
            val = row.get(col)
            if val is None or (isinstance(val, str) and not val.strip()):
                missing_val_rows += 1
                row_missing = True
                continue
            if not isinstance(val, str):
                bad_type_errors += 1
                row_invalid = True
                continue
            clean = val.strip()
            if clean not in VALID_VALUES_BY_COLUMN[col]:
                invalid_cat_errors += 1
                row_invalid = True
                continue
            col_counters[col][clean] += 1

        if not row_missing and not row_invalid:
            t = row["TimeOfDay"].strip()
            s = row["SessionType"].strip()
            g = row["GroupLoad"].strip()
            f = row["FacultyLoad"].strip()
            evidence_cells_seen.add((t, s, g, f))
            sc_parents_seen.add((t, s, g))
            fc_parents_seen.add(f)
            if require_hidden_columns:
                sq_parents_seen.add((row["StudentComfort"].strip(), row["FacultyComfort"].strip()))

    if missing_val_rows > 0:
        errors.append(f"{dataset_label} contains {missing_val_rows} missing/blank field value(s).")
    if bad_type_errors > 0:
        errors.append(f"{dataset_label} contains {bad_type_errors} non-string categorical value(s).")
    if invalid_cat_errors > 0:
        errors.append(f"{dataset_label} contains {invalid_cat_errors} invalid category value(s).")
    if dup_ids > 0:
        errors.append(f"{dataset_label} contains {dup_ids} duplicate source observation record_id(s).")

    # Check class imbalance
    distributions: Dict[str, Dict[str, int]] = {}
    for col in required_cols:
        distributions[col] = {
            st: col_counters[col].get(st, 0) for st in VALID_VALUES_BY_COLUMN[col]
        }
        total_col = sum(distributions[col].values())
        if total_col > 0:
            min_ratio = min(distributions[col].values()) / total_col
            if min_ratio == 0.0:
                warnings_list.append(f"{dataset_label}: column '{col}' is missing at least one state.")
            elif min_ratio < 0.05:
                warnings_list.append(
                    f"{dataset_label}: severe class imbalance in '{col}' (smallest share={min_ratio:.2%})."
                )

    # Check missing parent-state combinations
    expected_sc = {
        (t, s, g) for t in TIME_OF_DAY_STATES for s in SESSION_TYPE_STATES for g in LOAD_STATES
    }
    expected_fc = set(LOAD_STATES)
    expected_sq = {(sc, fc) for sc in COMFORT_STATES for fc in COMFORT_STATES}

    missing_parents: Dict[str, List[str]] = {
        "StudentComfort": sorted(f"{t}|{s}|{g}" for (t, s, g) in (expected_sc - sc_parents_seen)),
        "FacultyComfort": sorted(expected_fc - fc_parents_seen),
        "SlotQuality": (
            sorted(f"{sc}|{fc}" for (sc, fc) in (expected_sq - sq_parents_seen))
            if require_hidden_columns
            else []
        ),
    }
    for node_name, miss_list in missing_parents.items():
        if miss_list:
            warnings_list.append(
                f"{dataset_label}: {len(miss_list)} missing parent state(s) for {node_name}: {miss_list[:5]}"
            )

    return DatasetValidationSummary(
        is_valid=len(errors) == 0,
        record_count=len(records),
        errors=errors,
        warnings=warnings_list,
        class_distributions=distributions,
        missing_parent_states=missing_parents,
        evidence_cells_covered=len(evidence_cells_seen),
    )


def validate_no_split_leakage(
    train_records: Sequence[Dict[str, Any]],
    val_records: Sequence[Dict[str, Any]],
    test_records: Sequence[Dict[str, Any]],
) -> None:
    """
    Verifies zero `record_id` overlap and zero `scenario_id` overlap across
    training, validation, and testing splits.
    """
    splits = [("training", train_records), ("validation", val_records), ("testing", test_records)]
    for i in range(len(splits)):
        name_a, recs_a = splits[i]
        ids_a = {str(r["record_id"]).strip() for r in recs_a if r.get("record_id")}
        scens_a = {str(r["scenario_id"]).strip() for r in recs_a if r.get("scenario_id")}
        for j in range(i + 1, len(splits)):
            name_b, recs_b = splits[j]
            ids_b = {str(r["record_id"]).strip() for r in recs_b if r.get("record_id")}
            scens_b = {str(r["scenario_id"]).strip() for r in recs_b if r.get("scenario_id")}

            overlap_ids = ids_a.intersection(ids_b)
            if overlap_ids:
                raise DatasetValidationError(
                    f"Data leakage detected: {len(overlap_ids)} shared record_id(s) "
                    f"between {name_a} and {name_b} (e.g., {sorted(overlap_ids)[:3]})."
                )
            overlap_scens = scens_a.intersection(scens_b)
            if overlap_scens:
                raise DatasetValidationError(
                    f"Group leakage detected: {len(overlap_scens)} shared scenario_id(s) "
                    f"between {name_a} and {name_b} (e.g., {sorted(overlap_scens)[:3]})."
                )


# ============================================================================
# Parameter Learning — Frequency MLE & Add-Alpha (Laplace) Smoothing
# ============================================================================

def learn_cpts_mle(
    train_records: Sequence[Dict[str, str]],
    alpha: float = 1.0,
) -> Tuple[
    Dict[Tuple[str, str, str], Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[Tuple[str, str], Dict[str, float]],
    Dict[str, Any],
]:
    """
    Estimates all 25 CPT rows from observed 7-variable `train_records`:
      - When `alpha == 0.0`: ordinary unsmoothed Maximum Likelihood Estimation (MLE):
            P(X = x | Parents = u) = Count(X = x, Parents = u) / Count(Parents = u)
      - When `alpha > 0.0`: Add-Alpha / Laplace-smoothed estimator (default alpha=1.0):
            P(X = x | Parents = u) = (Count(X = x, Parents = u) + alpha) / (Count(Parents = u) + alpha * K)

    Returns `(student_cpt, faculty_cpt, slot_quality_cpt, count_diagnostics)`.
    """
    if alpha < 0.0 or not math.isfinite(alpha):
        raise ValueError(f"Smoothing parameter alpha must be >= 0.0, got {alpha!r}.")

    # Count occurrences across training rows only
    sc_counts: Dict[Tuple[str, str, str], Dict[str, int]] = {
        (t, s, g): {st: 0 for st in COMFORT_STATES}
        for t in TIME_OF_DAY_STATES
        for s in SESSION_TYPE_STATES
        for g in LOAD_STATES
    }
    fc_counts: Dict[str, Dict[str, int]] = {
        fl: {st: 0 for st in COMFORT_STATES} for fl in LOAD_STATES
    }
    sq_counts: Dict[Tuple[str, str], Dict[str, int]] = {
        (sc, fc): {st: 0 for st in SLOT_QUALITY_STATES}
        for sc in COMFORT_STATES
        for fc in COMFORT_STATES
    }

    for row in train_records:
        t = row["TimeOfDay"].strip()
        s = row["SessionType"].strip()
        g = row["GroupLoad"].strip()
        f = row["FacultyLoad"].strip()
        sc = row["StudentComfort"].strip()
        fc = row["FacultyComfort"].strip()
        sq = row["SlotQuality"].strip()

        sc_counts[(t, s, g)][sc] += 1
        fc_counts[f][fc] += 1
        sq_counts[(sc, fc)][sq] += 1

    def _estimate_binary(counts: Dict[str, int], states: Tuple[str, str], label: str) -> Dict[str, float]:
        s0, s1 = states
        c0 = counts[s0]
        c1 = counts[s1]
        total = c0 + c1
        k = len(states)
        denom = total + alpha * k
        if denom <= 0.0:
            raise ValueError(
                f"Zero training observations for parent configuration {label} with alpha=0.0 (unsmoothed MLE). "
                "Use alpha > 0 (e.g., Laplace smoothing alpha=1.0) to handle unseen parent states."
            )
        p0 = round((c0 + alpha) / denom, 6)
        p1 = round(1.0 - p0, 6)
        return {s0: p0, s1: p1}

    student_cpt: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    for key, cnt in sc_counts.items():
        student_cpt[key] = _estimate_binary(cnt, COMFORT_STATES, f"StudentComfort{key}")

    faculty_cpt: Dict[str, Dict[str, float]] = {}
    for key, cnt in fc_counts.items():
        faculty_cpt[key] = _estimate_binary(cnt, COMFORT_STATES, f"FacultyComfort[{key}]")

    slot_quality_cpt: Dict[Tuple[str, str], Dict[str, float]] = {}
    for key, cnt in sq_counts.items():
        slot_quality_cpt[key] = _estimate_binary(cnt, SLOT_QUALITY_STATES, f"SlotQuality{key}")

    validate_cpt_bundle(student_cpt, faculty_cpt, slot_quality_cpt)

    diagnostics = {
        "StudentComfort_counts": {f"{t}|{s}|{g}": dict(c) for (t, s, g), c in sc_counts.items()},
        "FacultyComfort_counts": {fl: dict(c) for fl, c in fc_counts.items()},
        "SlotQuality_counts": {f"{sc}|{fc}": dict(c) for (sc, fc), c in sq_counts.items()},
    }
    return student_cpt, faculty_cpt, slot_quality_cpt, diagnostics


# ============================================================================
# Optional Latent-Variable Expectation-Maximization (EM) Parameter Learning
# ============================================================================

def learn_cpts_em(
    train_records: Sequence[Dict[str, str]],
    alpha: float = 1.0,
    max_iters: int = 50,
    tol: float = 1e-5,
    restarts: int = 3,
    seed: int = 42,
) -> Tuple[
    Dict[Tuple[str, str, str], Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[Tuple[str, str], Dict[str, float]],
    Dict[str, Any],
]:
    """
    Learns CPT parameters when `StudentComfort` and `FacultyComfort` are UNOBSERVED
    (only TimeOfDay, SessionType, GroupLoad, FacultyLoad, and SlotQuality are given).

    E-step: For each training observation i = (t, s, g, f, sq), computes the exact
            posterior distribution over the 4 hidden states (sc, fc):
                q_i(sc, fc) ∝ P(sc | t, s, g) * P(fc | f) * P(sq | sc, fc)
    M-step: Aggregates expected sufficient statistics across all observations and
            updates each CPT with add-alpha smoothing.

    Identifiability Caveat:
    Latent states in EM are only identifiable up to permutation/label-flipping
    without external anchors; inferred hidden states should not be assumed to
    match human-reported comfort labels without empirical validation.
    """
    if alpha < 0.0:
        raise ValueError("alpha must be >= 0.0 for EM.")

    # Aggregate unique (t, s, g, f, sq) counts so each EM iteration is O(108) instead of O(N)!
    obs_counts: Counter = Counter(
        (
            r["TimeOfDay"].strip(),
            r["SessionType"].strip(),
            r["GroupLoad"].strip(),
            r["FacultyLoad"].strip(),
            r["SlotQuality"].strip(),
        )
        for r in train_records
    )

    sc_keys = [
        (t, s, g) for t in TIME_OF_DAY_STATES for s in SESSION_TYPE_STATES for g in LOAD_STATES
    ]
    fc_keys = list(LOAD_STATES)
    sq_keys = [(sc, fc) for sc in COMFORT_STATES for fc in COMFORT_STATES]

    rng = random.Random(seed)
    best_ll = -float("inf")
    best_bundle: Optional[Tuple[Any, Any, Any, List[float]]] = None

    for restart_idx in range(max(1, restarts)):
        # Reproducible slightly-ordered random initialization (softly breaking symmetry)
        sc_cpt = {}
        for k in sc_keys:
            base = 0.72 if k[0] == "morning" else (0.55 if k[0] == "midday" else 0.35)
            p = min(0.92, max(0.08, base + rng.uniform(-0.15, 0.15)))
            sc_cpt[k] = {"high": p, "low": 1.0 - p}

        fc_cpt = {}
        for k in fc_keys:
            base = 0.78 if k == "light" else (0.55 if k == "medium" else 0.30)
            p = min(0.92, max(0.08, base + rng.uniform(-0.15, 0.15)))
            fc_cpt[k] = {"high": p, "low": 1.0 - p}

        sq_cpt = {
            ("high", "high"): {"good": min(0.95, max(0.70, 0.88 + rng.uniform(-0.08, 0.05))), "poor": 0.0},
            ("high", "low"):  {"good": min(0.75, max(0.40, 0.58 + rng.uniform(-0.10, 0.10))), "poor": 0.0},
            ("low", "high"):  {"good": min(0.70, max(0.35, 0.50 + rng.uniform(-0.10, 0.10))), "poor": 0.0},
            ("low", "low"):   {"good": min(0.30, max(0.05, 0.15 + rng.uniform(-0.06, 0.06))), "poor": 0.0},
        }
        for k in sq_keys:
            sq_cpt[k]["poor"] = 1.0 - sq_cpt[k]["good"]

        ll_history: List[float] = []
        for _ in range(max_iters):
            # E-step expected sufficient statistics
            e_sc = {k: {"high": 0.0, "low": 0.0} for k in sc_keys}
            e_fc = {k: {"high": 0.0, "low": 0.0} for k in fc_keys}
            e_sq = {k: {"good": 0.0, "poor": 0.0} for k in sq_keys}
            total_ll = 0.0

            for (t, s, g, f, sq), weight in obs_counts.items():
                joint: Dict[Tuple[str, str], float] = {}
                marg = 0.0
                for sc in COMFORT_STATES:
                    for fc in COMFORT_STATES:
                        val = sc_cpt[(t, s, g)][sc] * fc_cpt[f][fc] * sq_cpt[(sc, fc)][sq]
                        joint[(sc, fc)] = val
                        marg += val
                marg = max(marg, 1e-15)
                total_ll += weight * math.log(marg)
                for (sc, fc), val in joint.items():
                    resp = (val / marg) * weight
                    e_sc[(t, s, g)][sc] += resp
                    e_fc[f][fc] += resp
                    e_sq[(sc, fc)][sq] += resp

            ll_history.append(round(total_ll, 4))

            # M-step with add-alpha smoothing
            for k in sc_keys:
                tot = e_sc[k]["high"] + e_sc[k]["low"] + 2.0 * alpha
                p_h = (e_sc[k]["high"] + alpha) / tot
                sc_cpt[k] = {"high": p_h, "low": 1.0 - p_h}
            for k in fc_keys:
                tot = e_fc[k]["high"] + e_fc[k]["low"] + 2.0 * alpha
                p_h = (e_fc[k]["high"] + alpha) / tot
                fc_cpt[k] = {"high": p_h, "low": 1.0 - p_h}
            for k in sq_keys:
                tot = e_sq[k]["good"] + e_sq[k]["poor"] + 2.0 * alpha
                p_g = (e_sq[k]["good"] + alpha) / tot
                sq_cpt[k] = {"good": p_g, "poor": 1.0 - p_g}

            if len(ll_history) >= 2 and abs(ll_history[-1] - ll_history[-2]) < tol:
                break

        if ll_history[-1] > best_ll:
            best_ll = ll_history[-1]
            best_bundle = (sc_cpt, fc_cpt, sq_cpt, ll_history)

    assert best_bundle is not None
    b_sc, b_fc, b_sq, best_hist = best_bundle

    # Round cleanly while ensuring exact sum == 1.0
    final_sc = {k: {"high": round(v["high"], 6), "low": round(1.0 - round(v["high"], 6), 6)} for k, v in b_sc.items()}
    final_fc = {k: {"high": round(v["high"], 6), "low": round(1.0 - round(v["high"], 6), 6)} for k, v in b_fc.items()}
    final_sq = {k: {"good": round(v["good"], 6), "poor": round(1.0 - round(v["good"], 6), 6)} for k, v in b_sq.items()}

    validate_cpt_bundle(final_sc, final_fc, final_sq)
    em_diagnostics = {
        "restarts": restarts,
        "iterations_completed": len(best_hist),
        "final_log_likelihood": best_hist[-1],
        "log_likelihood_history": best_hist,
        "identifiability_note": (
            "Hidden states (StudentComfort, FacultyComfort) were learned as latent variables "
            "via Expectation-Maximization; their semantic meaning is not guaranteed to match "
            "direct human comfort surveys without external validation."
        ),
    }
    return final_sc, final_fc, final_sq, em_diagnostics


# ============================================================================
# End-to-End Training Pipeline
# ============================================================================

def train_bbn_pipeline(
    dataset_path: Optional[Union[str, Path]] = None,
    train_path: Union[str, Path] = DEFAULT_TRAIN_PATH,
    val_path: Union[str, Path] = DEFAULT_VAL_PATH,
    test_path: Union[str, Path] = DEFAULT_TEST_PATH,
    source_type: str = "synthetic",
    algorithm: str = "mle",
    alpha: float = 1.0,
    seed: int = 42,
    min_train_size: int = MIN_REQUIRED_TRAINING_RECORDS,
    output_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
    run_evaluation: bool = True,
    include_scheduling_benchmarks: bool = True,
) -> Tuple[BBNModel, Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Loads, validates, splits (if a single `--dataset` file is provided), trains the
    7-node BBN on >= `min_train_size` valid training records, validates CPTs, saves
    model + metadata artifacts, and optionally runs held-out evaluation.
    """
    if source_type not in ("synthetic", "real"):
        raise ValueError(f"source_type must be 'synthetic' or 'real', got {source_type!r}.")
    if algorithm not in ("mle", "em"):
        raise ValueError(f"algorithm must be 'mle' or 'em', got {algorithm!r}.")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    require_hidden = algorithm == "mle"

    used_train_path = Path(train_path)
    used_val_path = Path(val_path)
    used_test_path = Path(test_path)

    if dataset_path is not None:
        raw_path = Path(dataset_path)
        all_records = load_csv_records(raw_path)
        full_val = validate_dataset_records(all_records, require_hidden_columns=require_hidden, dataset_label="input_dataset")
        if not full_val.is_valid:
            raise DatasetValidationError("; ".join(full_val.errors))
        total_n = len(all_records)
        if total_n < min_train_size + 100:
            raise DatasetValidationError(
                f"Single input dataset has only {total_n:,} records; need at least "
                f"{min_train_size:,} training records plus held-out validation/testing splits."
            )
        remaining = total_n - min_train_size
        val_n = remaining // 2
        test_n = remaining - val_n
        train_records, val_records, test_records = grouped_train_val_test_split(
            all_records, train_count=min_train_size, val_count=val_n, test_count=test_n, seed=seed
        )
        # Save derived splits cleanly inside output_dir/splits if custom dataset was supplied
        split_dir = out_dir / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        cols = list(all_records[0].keys())
        for fname, recs in (("train.csv", train_records), ("val.csv", val_records), ("test.csv", test_records)):
            with (split_dir / fname).open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                w.writerows(recs)
        used_train_path = split_dir / "train.csv"
        used_val_path = split_dir / "val.csv"
        used_test_path = split_dir / "test.csv"
        dataset_origin = str(raw_path)
    else:
        train_records = load_csv_records(used_train_path)
        val_records = load_csv_records(used_val_path) if used_val_path.exists() else []
        test_records = load_csv_records(used_test_path)
        try:
            dataset_origin = str(used_train_path.parent.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
        except ValueError:
            dataset_origin = str(used_train_path.parent)

    # Validate each split independently
    train_summary = validate_dataset_records(train_records, require_hidden_columns=require_hidden, dataset_label="training_data")
    if not train_summary.is_valid:
        raise DatasetValidationError("; ".join(train_summary.errors))

    if val_records:
        val_summary = validate_dataset_records(val_records, require_hidden_columns=require_hidden, dataset_label="validation_data")
        if not val_summary.is_valid:
            raise DatasetValidationError("; ".join(val_summary.errors))
    else:
        val_summary = DatasetValidationSummary(is_valid=True, record_count=0)

    test_summary = validate_dataset_records(test_records, require_hidden_columns=False, dataset_label="testing_data")
    if not test_summary.is_valid:
        raise DatasetValidationError("; ".join(test_summary.errors))

    # Enforce zero leakage across splits
    validate_no_split_leakage(train_records, val_records, test_records)

    # Mandatory minimum training record gate (10,000+ excluding val and test!)
    if train_summary.record_count < min_train_size:
        raise DatasetValidationError(
            f"Training rejected: found only {train_summary.record_count:,} valid training records "
            f"(excluding validation and testing), below the mandatory minimum of {min_train_size:,}."
        )

    # Parameter Learning strictly on `train_records`
    if algorithm == "mle":
        sc_cpt, fc_cpt, sq_cpt, learn_diag = learn_cpts_mle(train_records, alpha=alpha)
        algo_label = (
            "Maximum Likelihood Estimation (Unsmoothed MLE)"
            if alpha == 0.0
            else f"Add-Alpha Smoothed Maximum Likelihood Estimation (Laplace Smoothing, alpha={alpha})"
        )
    else:
        sc_cpt, fc_cpt, sq_cpt, learn_diag = learn_cpts_em(train_records, alpha=alpha, seed=seed)
        algo_label = f"Expectation-Maximization (Latent-Variable EM, alpha={alpha})"

    train_checksum = _sha256_file(used_train_path) if used_train_path.exists() else ""
    test_checksum = _sha256_file(used_test_path) if used_test_path.exists() else ""
    trained_at = datetime.now(timezone.utc).isoformat()

    dataset_name = (
        "Simulated Academic Scheduling Preference Dataset (Synthetic Fallback)"
        if source_type == "synthetic"
        else f"User-Supplied Real-World Dataset ({dataset_origin})"
    )
    if DEFAULT_DATASET_META_PATH.exists() and dataset_path is None:
        ds_meta = json.loads(DEFAULT_DATASET_META_PATH.read_text(encoding="utf-8"))
        dataset_name = str(ds_meta.get("dataset_name", dataset_name))

    training_metadata: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "training_status": "TRAINED",
        "trained_at_utc": trained_at,
        "training_algorithm": algo_label,
        "algorithm_code": algorithm,
        "estimator_note": (
            "Add-alpha smoothing is a regularized/smoothed estimator rather than ordinary unsmoothed MLE."
            if alpha > 0.0
            else "Ordinary unsmoothed Maximum Likelihood Estimation (MLE)."
        ),
        "dataset_name": dataset_name,
        "dataset_origin": dataset_origin,
        "dataset_classification": source_type,
        "is_real_world_data": source_type == "real",
        "academic_notice": (
            "Model trained on SYNTHETIC simulated preference observations. Results demonstrate "
            "data-driven BBN parameter learning mechanics, not verified real-world survey accuracy. "
            "Professor confirmation is required for academic acceptance."
            if source_type == "synthetic"
            else "Model trained on supplied real-world dataset."
        ),
        "training_records": train_summary.record_count,
        "validation_records": val_summary.record_count,
        "testing_records": test_summary.record_count,
        "total_records": train_summary.record_count + val_summary.record_count + test_summary.record_count,
        "minimum_training_records_enforced": min_train_size,
        "random_seed": seed,
        "smoothing_alpha": alpha,
        "learned_cpt_rows": {
            "StudentComfort": len(sc_cpt),
            "FacultyComfort": len(fc_cpt),
            "SlotQuality": len(sq_cpt),
            "total": len(sc_cpt) + len(fc_cpt) + len(sq_cpt),
        },
        "evidence_cells_covered_in_training": train_summary.evidence_cells_covered,
        "network_structure": {
            "nodes": BBN_STRUCTURE,
            "edges": [list(e) for e in BBN_EDGES],
        },
        "dataset_checksums_sha256": {
            "training": train_checksum,
            "testing": test_checksum,
        },
        "validation_warnings": train_summary.warnings + val_summary.warnings + test_summary.warnings,
        "learning_diagnostics": learn_diag,
    }

    trained_model = BBNModel(
        student_comfort_cpt=sc_cpt,
        faculty_comfort_cpt=fc_cpt,
        slot_quality_cpt=sq_cpt,
        model_source=BBN_MODE_TRAINED,
        model_version=MODEL_VERSION,
        metadata=training_metadata,
    )

    model_file = out_dir / "trained_bbn.json"
    meta_file = out_dir / "training_metadata.json"
    eval_file = out_dir / "evaluation_metrics.json"

    model_file.write_text(json.dumps(trained_model.to_serializable_dict(), indent=2), encoding="utf-8")
    meta_file.write_text(json.dumps(training_metadata, indent=2), encoding="utf-8")
    clear_trained_bbn_cache()

    eval_report: Optional[Dict[str, Any]] = None
    if run_evaluation:
        eval_report = evaluate_all_models(
            train_path=used_train_path,
            val_path=used_val_path if used_val_path.exists() else None,
            test_path=used_test_path,
            model_path=model_file,
            dataset_metadata_path=DEFAULT_DATASET_META_PATH if dataset_path is None else None,
            output_path=eval_file,
            include_scheduling_benchmarks=include_scheduling_benchmarks,
        )

    return trained_model, training_metadata, eval_report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the 7-node Bayesian Belief Network CPT parameters on >= 10,000 records."
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Optional single CSV dataset to split and train.")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH, help="Training split CSV path.")
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH, help="Validation split CSV path.")
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_PATH, help="Held-out testing split CSV path.")
    parser.add_argument(
        "--source-type",
        choices=("synthetic", "real"),
        default="synthetic",
        help="Honest provenance label: 'synthetic' or 'real' (default: synthetic).",
    )
    parser.add_argument(
        "--algorithm",
        choices=("mle", "em"),
        default="mle",
        help="Parameter learning method: 'mle' (frequency/add-alpha) or 'em' (latent hidden nodes).",
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Add-alpha Laplace smoothing parameter (default: 1.0; 0.0 for unsmoothed MLE).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--min-train-size", type=int, default=MIN_REQUIRED_TRAINING_RECORDS, help="Minimum required valid training records (default: 10000).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Output directory for trained_bbn.json, training_metadata.json, evaluation_metrics.json.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip held-out test evaluation step.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    model, meta, eval_rep = train_bbn_pipeline(
        dataset_path=args.dataset,
        train_path=args.train_path,
        val_path=args.val_path,
        test_path=args.test_path,
        source_type=args.source_type,
        algorithm=args.algorithm,
        alpha=args.alpha,
        seed=args.seed,
        min_train_size=args.min_train_size,
        output_dir=args.output_dir,
        run_evaluation=not args.skip_eval,
    )

    print("=" * 76)
    print("BBN TRAINING COMPLETE")
    print("=" * 76)
    print(f"Model Version  : {meta['model_version']} ({meta['training_status']})")
    print(f"Dataset Type   : {meta['dataset_classification'].upper()} — {meta['dataset_name']}")
    print(f"Algorithm      : {meta['training_algorithm']}")
    print(f"Training Rows  : {meta['training_records']:,} (min enforced: {meta['minimum_training_records_enforced']:,})")
    print(f"Validation Rows: {meta['validation_records']:,}")
    print(f"Testing Rows   : {meta['testing_records']:,}")
    print(f"Learned CPTs   : {meta['learned_cpt_rows']['total']} rows (18 SC + 3 FC + 4 SQ)")
    print(f"Saved Artifacts: {args.output_dir / 'trained_bbn.json'}")
    if eval_rep is not None:
        tm = eval_rep["models"]["trained_bbn"]
        hm = eval_rep["models"]["heuristic_bbn"]
        bm = eval_rep["models"]["majority_baseline"]
        print("-" * 76)
        print("Held-Out Test Evaluation (2,500 independent test records, evidence-only inputs):")
        print(f"  Majority Baseline -> Acc={bm['accuracy']:.4f}  F1={bm['f1_score']:.4f}  Brier={bm['brier_score']:.4f}  LogLoss={bm['log_loss']:.4f}")
        print(f"  Heuristic BBN     -> Acc={hm['accuracy']:.4f}  F1={hm['f1_score']:.4f}  Brier={hm['brier_score']:.4f}  LogLoss={hm['log_loss']:.4f}  AUC={hm['roc_auc']:.4f}  ECE={hm['ece']:.4f}")
        print(f"  Trained BBN       -> Acc={tm['accuracy']:.4f}  F1={tm['f1_score']:.4f}  Brier={tm['brier_score']:.4f}  LogLoss={tm['log_loss']:.4f}  AUC={tm['roc_auc']:.4f}  ECE={tm['ece']:.4f}")
    print("=" * 76)


if __name__ == "__main__":
    main()
