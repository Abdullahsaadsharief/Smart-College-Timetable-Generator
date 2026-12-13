"""
tests/test_bbn_training.py — Automated Unit Tests for Dataset Validation & BBN Training
Covers:
1. Reproducible synthetic dataset generation, coverage of all 54 evidence cells, and synthetic labeling.
2. Dataset validation (missing values, invalid categories, bad types, duplicate record_ids, class imbalance).
3. Grouped train/val/test splitting and zero-leakage checks (`record_id` & `scenario_id`).
4. Mandatory >= 10,000 valid training records enforcement (test records never counted as training).
5. Exact frequency MLE (`alpha=0.0`) and Add-Alpha Laplace smoothing (`alpha>0`) formulas.
6. Handling missing parent-state configurations under unsmoothed MLE vs Laplace smoothing.
7. Optional latent-variable EM parameter learning when hidden columns are absent.
8. Trained model JSON serialization, deserialization, and strict rejection of missing/corrupt/small artifacts.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from bbn import (
    BBN_MODE_TRAINED,
    BBNModel,
    TrainedBBNLoadError,
    clear_trained_bbn_cache,
    load_trained_bbn,
    validate_cpt_bundle,
)
from scripts.generate_training_data import (
    generate_synthetic_records,
    grouped_train_val_test_split,
)
from train_bbn import (
    DatasetValidationError,
    learn_cpts_em,
    learn_cpts_mle,
    train_bbn_pipeline,
    validate_dataset_records,
    validate_no_split_leakage,
)


class TestBBNTrainingPipeline(unittest.TestCase):
    """Tests dataset generation, validation, zero leakage, MLE/Laplace/EM learning, and serialization."""

    def test_01_reproducible_synthetic_generation_and_54_cell_coverage(self) -> None:
        r1 = generate_synthetic_records(total_records=1_200, seed=123)
        r2 = generate_synthetic_records(total_records=1_200, seed=123)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 1_200)

        cells = {(r["TimeOfDay"], r["SessionType"], r["GroupLoad"], r["FacultyLoad"]) for r in r1}
        self.assertEqual(len(cells), 54)

    def test_02_dataset_validation_detects_missing_invalid_and_duplicate_ids(self) -> None:
        good = generate_synthetic_records(total_records=200, seed=7)
        summary = validate_dataset_records(good, require_hidden_columns=True, dataset_label="good")
        self.assertTrue(summary.is_valid)
        self.assertEqual(summary.record_count, 200)

        # Missing value
        bad_missing = [dict(r) for r in good]
        bad_missing[5]["TimeOfDay"] = ""
        self.assertFalse(validate_dataset_records(bad_missing).is_valid)

        # Invalid category
        bad_cat = [dict(r) for r in good]
        bad_cat[3]["SlotQuality"] = "excellent"
        self.assertFalse(validate_dataset_records(bad_cat).is_valid)

        # Non-string dtype
        bad_type = [dict(r) for r in good]
        bad_type[2]["GroupLoad"] = 2  # type: ignore[assignment]
        self.assertFalse(validate_dataset_records(bad_type).is_valid)

        # Duplicate record_id
        bad_dup = [dict(r) for r in good]
        bad_dup[1]["record_id"] = bad_dup[0]["record_id"]
        res_dup = validate_dataset_records(bad_dup)
        self.assertFalse(res_dup.is_valid)
        self.assertTrue(any("duplicate" in e.lower() for e in res_dup.errors))

    def test_03_grouped_split_and_leakage_detection(self) -> None:
        recs = generate_synthetic_records(total_records=1_000, seed=99)
        train, val, test = grouped_train_val_test_split(
            recs, train_count=600, val_count=200, test_count=200, seed=99
        )
        self.assertEqual((len(train), len(val), len(test)), (600, 200, 200))
        # Must pass zero-leakage validation
        validate_no_split_leakage(train, val, test)

        # Inject record_id overlap -> must raise DatasetValidationError
        leaked_test = list(test)
        leaked_test[0] = dict(train[0])
        with self.assertRaises(DatasetValidationError):
            validate_no_split_leakage(train, val, leaked_test)

        # Inject scenario_id overlap with distinct record_id -> must raise DatasetValidationError
        leaked_scen = list(test)
        leaked_scen[0] = {**test[0], "record_id": "UNIQUE_999999", "scenario_id": train[0]["scenario_id"]}
        with self.assertRaises(DatasetValidationError):
            validate_no_split_leakage(train, val, leaked_scen)

    def test_04_minimum_10000_training_records_strictly_enforced(self) -> None:
        """
        Even if train (8,000) + val (2,000) + test (2,000) = 12,000 >= 10,000,
        training must FAIL because only 8,000 records are in the training split.
        """
        recs = generate_synthetic_records(total_records=12_000, seed=11)
        train, val, test = grouped_train_val_test_split(
            recs, train_count=8_000, val_count=2_000, test_count=2_000, seed=11
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            import csv
            cols = list(recs[0].keys())
            for name, data in (("train.csv", train), ("val.csv", val), ("test.csv", test)):
                with (tmp_path / name).open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=cols)
                    w.writeheader()
                    w.writerows(data)

            with self.assertRaises(DatasetValidationError):
                train_bbn_pipeline(
                    train_path=tmp_path / "train.csv",
                    val_path=tmp_path / "val.csv",
                    test_path=tmp_path / "test.csv",
                    min_train_size=10_000,
                    output_dir=tmp_path / "models",
                    run_evaluation=False,
                )
            self.assertFalse((tmp_path / "models" / "trained_bbn.json").exists())

    def test_05_mle_and_laplace_smoothing_exact_formulas_and_missing_parent_handling(self) -> None:
        # Build small controlled dataset covering all 18/3/4 parent states
        recs = generate_synthetic_records(total_records=600, seed=5)
        sc_mle, fc_mle, sq_mle, diag = learn_cpts_mle(recs, alpha=0.0)
        sc_lap, fc_lap, sq_lap, _ = learn_cpts_mle(recs, alpha=1.0)
        validate_cpt_bundle(sc_mle, fc_mle, sq_mle)
        validate_cpt_bundle(sc_lap, fc_lap, sq_lap)

        # Verify exact unsmoothed MLE vs Laplace formula on FacultyComfort["light"]
        light_counts = diag["FacultyComfort_counts"]["light"]
        h, l = light_counts["high"], light_counts["low"]
        self.assertAlmostEqual(fc_mle["light"]["high"], h / (h + l), places=5)
        self.assertAlmostEqual(fc_lap["light"]["high"], (h + 1.0) / (h + l + 2.0), places=5)

        # Remove all "heavy" faculty rows -> alpha=0.0 must fail, alpha=1.0 must produce 0.50/0.50
        no_heavy_fac = [r for r in recs if r["FacultyLoad"] != "heavy"]
        with self.assertRaises(ValueError):
            learn_cpts_mle(no_heavy_fac, alpha=0.0)

        _, fc_missing, _, _ = learn_cpts_mle(no_heavy_fac, alpha=1.0)
        self.assertAlmostEqual(fc_missing["heavy"]["high"], 0.5, places=6)
        self.assertAlmostEqual(fc_missing["heavy"]["low"], 0.5, places=6)

    def test_06_latent_em_parameter_learning_without_hidden_columns(self) -> None:
        recs = generate_synthetic_records(total_records=1_200, seed=21)
        # Strip StudentComfort & FacultyComfort completely
        observed_only = [
            {
                "TimeOfDay": r["TimeOfDay"],
                "SessionType": r["SessionType"],
                "GroupLoad": r["GroupLoad"],
                "FacultyLoad": r["FacultyLoad"],
                "SlotQuality": r["SlotQuality"],
            }
            for r in recs
        ]
        sc_em, fc_em, sq_em, em_diag = learn_cpts_em(observed_only, alpha=1.0, max_iters=25, restarts=2, seed=21)
        validate_cpt_bundle(sc_em, fc_em, sq_em)
        self.assertGreaterEqual(em_diag["iterations_completed"], 2)
        hist = em_diag["log_likelihood_history"]
        self.assertGreaterEqual(hist[-1], hist[0] - 1e-4)

    def test_07_model_serialization_and_corrupt_or_missing_artifact_handling(self) -> None:
        clear_trained_bbn_cache()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. Missing file -> TrainedBBNLoadError
            with self.assertRaises(TrainedBBNLoadError):
                load_trained_bbn(tmp_path / "does_not_exist.json")

            # 2. Corrupt JSON -> TrainedBBNLoadError
            corrupt = tmp_path / "corrupt.json"
            corrupt.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(TrainedBBNLoadError):
                load_trained_bbn(corrupt)

            # 3. Valid CPTs but < 10,000 training records -> TrainedBBNLoadError
            recs = generate_synthetic_records(total_records=600, seed=3)
            sc, fc, sq, _ = learn_cpts_mle(recs, alpha=1.0)
            small_model = BBNModel(
                student_comfort_cpt=sc,
                faculty_comfort_cpt=fc,
                slot_quality_cpt=sq,
                model_source=BBN_MODE_TRAINED,
                model_version="test-small",
                metadata={"training_records": 500},
            )
            small_path = tmp_path / "small.json"
            small_path.write_text(json.dumps(small_model.to_serializable_dict()), encoding="utf-8")
            with self.assertRaises(TrainedBBNLoadError):
                load_trained_bbn(small_path, require_min_records=10_000)

            # 4. Valid artifact with >= 10,000 training records -> loads cleanly
            valid_model = BBNModel(
                student_comfort_cpt=sc,
                faculty_comfort_cpt=fc,
                slot_quality_cpt=sq,
                model_source=BBN_MODE_TRAINED,
                model_version="test-valid",
                metadata={"training_records": 10_000},
            )
            valid_path = tmp_path / "valid.json"
            valid_path.write_text(json.dumps(valid_model.to_serializable_dict()), encoding="utf-8")
            loaded = load_trained_bbn(valid_path, require_min_records=10_000)
            self.assertTrue(loaded.is_trained)
            self.assertEqual(loaded.total_cpt_rows, 25)
            self.assertEqual(loaded.student_comfort_cpt, sc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
