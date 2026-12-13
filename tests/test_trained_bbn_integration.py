"""
tests/test_trained_bbn_integration.py — End-to-End Integration Tests for Trained BBN + CSP + UI
Covers:
1. Preserved original heuristic BBN produces exact original probabilities (`0.8822`, `0.3282`).
2. Data-trained BBN performs exact marginalization and multi-period lab averaging using learned CPTs.
3. All three scheduling modes (`csp_only`, `heuristic`, `trained`) succeed and pass independent
   `constraints.validate_timetable()` with 0 conflicts on both `sample_data.json` and
   `demanding_sample_data.json`.
4. Explicit `bbn_mode='trained'` refuses to silently fall back to heuristic when the trained
   artifact is missing or corrupted (returns `stage_failed='BBN_MODEL_LOAD'`).
5. `TimetableSessionStateManager` tracks 3-mode changes (`csp_only`, `trained`, `heuristic`)
   and marks prior timetables as outdated on every mode transition.
6. Streamlit `AppTest` smoke test verifying all 8 pages including `BBN Model Training & Evaluation`
   and 3-mode comparison run cleanly with 0 exceptions.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import TimetableSessionStateManager, build_bbn_cpt_dataframes
from bbn import (
    BBN_MODE_CSP_ONLY,
    BBN_MODE_HEURISTIC,
    BBN_MODE_TRAINED,
    DEFAULT_TRAINED_MODEL_PATH,
    get_heuristic_bbn,
    load_trained_bbn,
    predict_slot_quality,
    score_slot,
)
from constraints import validate_timetable
from data import load_data_from_json, load_sample_data, validate_and_prepare_data
from evaluate_bbn import DEFAULT_DEMANDING_DATA_PATH, compare_scheduling_modes
from timetable_utils import run_scheduling_pipeline


class TestTrainedBBNIntegration(unittest.TestCase):
    """End-to-end integration tests across BBN modes, CSP, demanding dataset, and Streamlit UI."""

    def test_01_heuristic_bbn_preserves_exact_original_probabilities(self) -> None:
        h = get_heuristic_bbn()
        self.assertFalse(h.is_trained)
        self.assertAlmostEqual(
            predict_slot_quality("morning", "lecture", "light", "light", model=h),
            0.8822,
            places=4,
        )
        self.assertAlmostEqual(
            predict_slot_quality("afternoon", "lecture", "heavy", "heavy", model=h),
            0.32824,
            places=4,
        )

    def test_02_trained_bbn_differs_from_heuristic_and_averages_multiperiod_labs(self) -> None:
        h = get_heuristic_bbn()
        t = load_trained_bbn(DEFAULT_TRAINED_MODEL_PATH)
        self.assertTrue(t.is_trained)

        p_morn_t = predict_slot_quality("morning", "lecture", "light", "light", model=t)
        p_aft_t = predict_slot_quality("afternoon", "lecture", "heavy", "heavy", model=t)
        self.assertGreater(p_morn_t, p_aft_t)

        # Learned CPT probabilities from independent simulation should differ from original heuristic CPTs
        p_morn_h = predict_slot_quality("morning", "lecture", "light", "light", model=h)
        self.assertNotAlmostEqual(p_morn_t, p_morn_h, places=3)

        # Multi-period lab averaging under trained model
        lab_slots = [
            {"slot_id": "MON_2", "day": "Monday", "period": 2},
            {"slot_id": "MON_3", "day": "Monday", "period": 3},
        ]
        lab_task = {
            "task_id": "LAB_T",
            "faculty_id": "FAC_01",
            "student_group": "CSE_3A",
            "duration": 2,
            "room_type": "lab",
            "consecutive_slots": lab_slots,
        }
        expected_avg = round(
            (
                predict_slot_quality("morning", "lab", "light", "light", model=t)
                + predict_slot_quality("midday", "lab", "light", "light", model=t)
            )
            / 2.0,
            6,
        )
        actual = score_slot(lab_task, lab_slots[0], None, [], model=t)
        self.assertAlmostEqual(actual, expected_avg, places=6)

    def test_03_all_three_modes_produce_valid_conflict_free_timetables_on_both_datasets(self) -> None:
        datasets = [
            ("sample_data", load_sample_data()),
            ("demanding_sample_data", load_data_from_json(DEFAULT_DEMANDING_DATA_PATH)),
        ]
        for label, raw in datasets:
            prepared = validate_and_prepare_data(raw, raise_on_error=True)
            comp = compare_scheduling_modes(raw, dataset_label=label)
            for mode in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
                m = comp["modes"][mode]
                self.assertTrue(m["is_valid_and_successful"], f"{label}/{mode} failed")
                self.assertEqual(m["hard_constraint_violations"], 0)
                self.assertEqual(m["unscheduled_sessions"], 0)

            # Verify direct run_scheduling_pipeline in trained mode passes validate_timetable
            out_tr = run_scheduling_pipeline(raw, bbn_mode=BBN_MODE_TRAINED)
            self.assertTrue(out_tr.is_valid_and_successful)
            self.assertEqual(out_tr.bbn_model_source, BBN_MODE_TRAINED)
            audit = validate_timetable(
                out_tr.schedule_result.timetable, data=prepared, subjects=prepared["subjects"]
            )
            self.assertTrue(audit.is_valid)
            self.assertEqual(len(audit.issues), 0)

    def test_04_missing_trained_artifact_never_silently_claims_trained(self) -> None:
        raw = load_sample_data()
        with tempfile.TemporaryDirectory() as tmp:
            missing_path = Path(tmp) / "missing_trained_bbn.json"
            outcome = run_scheduling_pipeline(
                raw, bbn_mode=BBN_MODE_TRAINED, model_path=missing_path
            )
            self.assertFalse(outcome.is_valid_and_successful)
            self.assertEqual(outcome.stage_failed, "BBN_MODEL_LOAD")
            self.assertEqual(outcome.status_code, "TRAINED_BBN_UNAVAILABLE")
            self.assertIsNotNone(outcome.bbn_warning)

    def test_05_session_state_manager_3_mode_outdated_detection_and_cpt_builders(self) -> None:
        state: Dict[str, Any] = {}
        mgr = TimetableSessionStateManager(state)
        self.assertEqual(mgr.bbn_mode, BBN_MODE_CSP_ONLY)

        out1 = mgr.generate_or_regenerate_timetable()
        self.assertTrue(out1.is_valid_and_successful)
        self.assertFalse(mgr.is_result_outdated())

        mgr.set_bbn_mode(BBN_MODE_TRAINED)
        self.assertTrue(mgr.is_result_outdated())
        out2 = mgr.generate_or_regenerate_timetable()
        self.assertTrue(out2.is_valid_and_successful)
        self.assertEqual(out2.bbn_model_source, BBN_MODE_TRAINED)
        self.assertFalse(mgr.is_result_outdated())

        mgr.set_bbn_mode(BBN_MODE_HEURISTIC)
        self.assertTrue(mgr.is_result_outdated())
        out3 = mgr.generate_or_regenerate_timetable()
        self.assertTrue(out3.is_valid_and_successful)
        self.assertEqual(out3.bbn_model_source, BBN_MODE_HEURISTIC)
        self.assertFalse(mgr.is_result_outdated())

        trained_cpts = build_bbn_cpt_dataframes(model=load_trained_bbn(DEFAULT_TRAINED_MODEL_PATH))
        self.assertEqual(len(trained_cpts["StudentComfort"]), 18)
        self.assertEqual(len(trained_cpts["FacultyComfort"]), 3)
        self.assertEqual(len(trained_cpts["SlotQuality"]), 4)

    def test_06_streamlit_app_smoke_test_all_8_pages_and_3_mode_compare(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py")).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)

        # Visit every sidebar section (all 8 sections including BBN Model Training & Evaluation)
        self.assertEqual(len(at.sidebar.radio[0].options), 8)
        for opt in at.sidebar.radio[0].options:
            at.sidebar.radio[0].set_value(opt).run(timeout=25)
            self.assertEqual(len(at.exception), 0, f"{opt}: {at.exception}")

        # Open Generate Timetable, run 3-mode comparison, enable trained BBN, generate
        gen_opt = next(o for o in at.sidebar.radio[0].options if "Generate Timetable" in o)
        at.sidebar.radio[0].set_value(gen_opt).run(timeout=25)
        at.main.button[1].click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(at.session_state["comparison_snapshot"]["ok"])

        at.sidebar.checkbox[1].check().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        at.main.button[0].click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(at.session_state["last_outcome"].is_valid_and_successful)
        self.assertEqual(at.session_state["last_outcome"].bbn_model_source, BBN_MODE_TRAINED)


if __name__ == "__main__":
    unittest.main(verbosity=2)
