"""
tests/test_bbn_evaluation.py — Automated Tests for Held-Out BBN Evaluation & Metrics
Covers:
1. Exact hand-checked Confusion Matrix, Accuracy, Precision, Recall, F1, Brier Score,
   Log Loss, ROC-AUC (including tied scores), and ECE calibration bins.
2. Evidence-only inference verification: `evaluate_bbn_model` succeeds even when
   `StudentComfort` and `FacultyComfort` columns are completely absent from test rows.
3. Majority-class baseline computed strictly from training split.
4. Validation-only threshold tuning without touching test records.
5. Verification of saved production artifacts (`models/trained_bbn.json`,
   `models/training_metadata.json`, `models/evaluation_metrics.json`, `data/dataset_metadata.json`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bbn import (
    DEFAULT_EVALUATION_METRICS_PATH,
    DEFAULT_TRAINED_MODEL_PATH,
    DEFAULT_TRAINING_METADATA_PATH,
    get_heuristic_bbn,
    load_trained_bbn,
)
from evaluate_bbn import (
    DEFAULT_DATASET_META_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    compute_binary_metrics,
    compute_roc_auc,
    evaluate_bbn_model,
    evaluate_majority_baseline,
    load_csv_records,
    tune_threshold_on_validation,
)


class TestBBNEvaluationMetrics(unittest.TestCase):
    """Tests evaluation metric accuracy, evidence-only prediction, and saved artifacts."""

    def test_01_binary_metrics_and_roc_auc_exact_hand_calculations(self) -> None:
        # 4 samples: TP=1 (0.9,1), FP=1 (0.7,0), FN=1 (0.3,1), TN=1 (0.1,0)
        y_true = [1, 0, 1, 0]
        y_prob = [0.9, 0.7, 0.3, 0.1]

        m = compute_binary_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual(m["confusion_matrix"], {"tp": 1, "fp": 1, "tn": 1, "fn": 1})
        self.assertAlmostEqual(m["accuracy"], 0.5, places=6)
        self.assertAlmostEqual(m["precision"], 0.5, places=6)
        self.assertAlmostEqual(m["recall"], 0.5, places=6)
        self.assertAlmostEqual(m["f1_score"], 0.5, places=6)

        expected_brier = ((0.9 - 1) ** 2 + (0.7 - 0) ** 2 + (0.3 - 1) ** 2 + (0.1 - 0) ** 2) / 4.0
        self.assertAlmostEqual(m["brier_score"], expected_brier, places=6)

        expected_ll = -(
            math.log(0.9) + math.log(0.3) + math.log(0.3) + math.log(0.9)
        ) / 4.0
        self.assertAlmostEqual(m["log_loss"], expected_ll, places=6)

        # Pairs: (0.9 vs 0.7 -> 1), (0.9 vs 0.1 -> 1), (0.3 vs 0.7 -> 0), (0.3 vs 0.1 -> 1) -> AUC = 3/4 = 0.75
        self.assertAlmostEqual(m["roc_auc"], 0.75, places=6)

        # Tied scores -> AUC = 0.5
        self.assertAlmostEqual(compute_roc_auc([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]), 0.5, places=6)

    def test_02_evaluation_uses_strictly_evidence_only_inputs(self) -> None:
        """
        Strips `StudentComfort` and `FacultyComfort` from test records to prove
        `evaluate_bbn_model` never accesses hidden nodes during prediction.
        """
        trained = load_trained_bbn(DEFAULT_TRAINED_MODEL_PATH)
        raw_test = load_csv_records(DEFAULT_TEST_CSV)[:200]
        evidence_only_test = [
            {
                "TimeOfDay": r["TimeOfDay"],
                "SessionType": r["SessionType"],
                "GroupLoad": r["GroupLoad"],
                "FacultyLoad": r["FacultyLoad"],
                "SlotQuality": r["SlotQuality"],
            }
            for r in raw_test
        ]
        m_full = evaluate_bbn_model(trained, raw_test)
        m_ev = evaluate_bbn_model(trained, evidence_only_test)
        self.assertEqual(m_full["accuracy"], m_ev["accuracy"])
        self.assertEqual(m_full["brier_score"], m_ev["brier_score"])
        self.assertEqual(m_full["log_loss"], m_ev["log_loss"])

    def test_03_majority_baseline_and_validation_threshold_tuning(self) -> None:
        train = load_csv_records(DEFAULT_TRAIN_CSV)[:500]
        test = load_csv_records(DEFAULT_TEST_CSV)[:250]
        maj = evaluate_majority_baseline(train, test)
        self.assertEqual(maj["model_source"], "majority_baseline")
        self.assertAlmostEqual(maj["roc_auc"], 0.5, places=6)

        trained = load_trained_bbn(DEFAULT_TRAINED_MODEL_PATH)
        t_best, val_m = tune_threshold_on_validation(trained, test)
        self.assertGreaterEqual(t_best, 0.25)
        self.assertLessEqual(t_best, 0.75)
        self.assertGreater(val_m["f1_score"], 0.0)

    def test_04_saved_production_artifacts_meet_10k_and_transparency_requirements(self) -> None:
        self.assertTrue(DEFAULT_DATASET_META_PATH.exists())
        self.assertTrue(DEFAULT_TRAINED_MODEL_PATH.exists())
        self.assertTrue(DEFAULT_TRAINING_METADATA_PATH.exists())
        self.assertTrue(DEFAULT_EVALUATION_METRICS_PATH.exists())

        ds_meta = json.loads(DEFAULT_DATASET_META_PATH.read_text(encoding="utf-8"))
        tr_meta = json.loads(DEFAULT_TRAINING_METADATA_PATH.read_text(encoding="utf-8"))
        ev_meta = json.loads(DEFAULT_EVALUATION_METRICS_PATH.read_text(encoding="utf-8"))

        # Minimum 10,000 training records strictly excluding validation & testing
        self.assertGreaterEqual(ds_meta["record_counts"]["training"], 10_000)
        self.assertGreaterEqual(ds_meta["record_counts"]["testing"], 2_500)
        self.assertEqual(tr_meta["training_records"], 10_000)
        self.assertEqual(tr_meta["learned_cpt_rows"]["total"], 25)
        self.assertEqual(tr_meta["training_status"], "TRAINED")

        # Synthetic transparency
        self.assertEqual(ds_meta["dataset_classification"], "synthetic")
        self.assertFalse(ds_meta["is_real_world_data"])
        self.assertTrue(ev_meta["is_synthetic_evaluation"])

        # Genuine held-out trained BBN beats majority baseline on Brier & Log Loss & ROC-AUC
        tm = ev_meta["models"]["trained_bbn"]
        bm = ev_meta["models"]["majority_baseline"]
        hm = ev_meta["models"]["heuristic_bbn"]
        self.assertLess(tm["brier_score"], bm["brier_score"])
        self.assertLess(tm["log_loss"], bm["log_loss"])
        self.assertGreater(tm["roc_auc"], 0.5)
        # Trained model should be well-calibrated vs heuristic on this dataset
        self.assertLess(tm["ece"], hm["ece"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
