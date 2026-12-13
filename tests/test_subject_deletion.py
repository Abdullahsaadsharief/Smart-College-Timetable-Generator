"""
tests/test_subject_deletion.py — Automated Tests for Subject & Laboratory Deletion

Covers all 20 required scenarios plus Undo Last Deletion and multi-section datasets:
  1. Add a new subject (CN) and delete it.
  2. Delete an existing sample subject (DBMS).
  3. Delete an existing laboratory course (DSA_LAB + 2x2 lab period reduction check).
  4. Cancel a deletion in the confirmation dialog without modifying data.
  5. Delete a subject after generating a timetable.
  6. Verify previously generated timetable and comparison snapshot become outdated.
  7. Regenerate timetable and confirm deleted subject is absent.
  8. Verify all remaining subjects are scheduled with exact weekly counts.
  9. Verify faculty members remain available and unmodified.
 10. Verify classrooms, laboratories, slots, equipment, and student groups remain unchanged.
 11. Verify updated subject, laboratory course, weekly session, and period counts.
 12. Verify updated faculty and student group workloads.
 13. Handle a nonexistent subject ID gracefully without crashing.
 14. Handle repeated deletion attempts safely.
 15. Delete the last remaining subject without crashing (empty state & disabled generation).
 16. Restore original sample dataset (confirming disk JSON is untouched & undo clears).
 17. Generate timetables using all three scheduling modes (csp_only, heuristic, trained) after deletion.
 18. Verify zero hard-constraint violations via independent `constraints.validate_timetable()`.
 19. Verify BBN training CSVs and trained CPT artifacts remain byte-for-byte unchanged.
 20. Verify subject deletion persists across Streamlit reruns, page navigation, and Undo Last Deletion.
"""

from __future__ import annotations

import copy
import hashlib
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import TimetableSessionStateManager
from bbn import (
    BBN_MODE_CSP_ONLY,
    BBN_MODE_HEURISTIC,
    BBN_MODE_TRAINED,
    DEFAULT_EVALUATION_METRICS_PATH,
    DEFAULT_TRAINED_MODEL_PATH,
    DEFAULT_TRAINING_METADATA_PATH,
)
from constraints import validate_timetable
from data import DEFAULT_SAMPLE_DATA_PATH, load_data_from_json, validate_and_prepare_data
from evaluate_bbn import (
    DEFAULT_DEMANDING_DATA_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
)
from timetable_utils import (
    compute_dashboard_metrics,
    compute_workload_breakdowns,
    delete_subject_from_dataset,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestSubjectAndLabDeletion(unittest.TestCase):
    """Comprehensive controller, pipeline, and Streamlit AppTest verification for subject deletion."""

    def setUp(self) -> None:
        self.state: Dict[str, Any] = {}
        self.manager = TimetableSessionStateManager(self.state)

    # ------------------------------------------------------------------------
    # Scenarios 1, 11, 12: Add CN (3 sessions), verify counts & workloads, delete CN
    # ------------------------------------------------------------------------
    def test_01_add_and_delete_new_subject_updates_counts_and_workloads(self) -> None:
        base_metrics = compute_dashboard_metrics(self.manager.raw_data)
        base_loads = compute_workload_breakdowns(self.manager.raw_data)

        self.manager.add_or_update_subject(
            subject_id="CN",
            name="Computer Networks",
            faculty_id="FAC_02",
            group_id="CSE_3B",
            weekly_sessions=3,
            duration=1,
            room_type="classroom",
            required_capacity=50,
            required_resources=["projector"],
        )
        added_metrics = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(added_metrics["total_subjects"], base_metrics["total_subjects"] + 1)
        self.assertEqual(added_metrics["total_weekly_sessions"], base_metrics["total_weekly_sessions"] + 3)
        self.assertEqual(added_metrics["total_required_periods"], base_metrics["total_required_periods"] + 3)

        added_loads = compute_workload_breakdowns(self.manager.raw_data)
        self.assertEqual(added_loads["faculty"]["FAC_02"]["sessions"], base_loads["faculty"]["FAC_02"]["sessions"] + 3)
        self.assertEqual(added_loads["groups"]["CSE_3B"]["sessions"], base_loads["groups"]["CSE_3B"]["sessions"] + 3)

        res = self.manager.delete_subject("CN", group_id="CSE_3B")
        self.assertTrue(res["deleted"])
        self.assertEqual(res["message"], "Computer Networks (CN) deleted successfully.")

        after_metrics = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(after_metrics, base_metrics)
        after_loads = compute_workload_breakdowns(self.manager.raw_data)
        self.assertEqual(after_loads, base_loads)

    # ------------------------------------------------------------------------
    # Scenarios 2, 3, 9, 10: Delete sample lecture & laboratory course, preserve shared entities
    # ------------------------------------------------------------------------
    def test_02_delete_sample_subject_and_lab_preserves_shared_entities_and_period_math(self) -> None:
        orig_faculty = copy.deepcopy(self.manager.raw_data["faculty"])
        orig_rooms = copy.deepcopy(self.manager.raw_data["rooms"])
        orig_groups = copy.deepcopy(self.manager.raw_data["groups"])
        orig_slots = copy.deepcopy(self.manager.raw_data["slots"])

        # Delete existing sample lecture DBMS (3 weekly sessions, 3 periods)
        m0 = compute_dashboard_metrics(self.manager.raw_data)
        r_lec = self.manager.delete_subject("DBMS")
        self.assertTrue(r_lec["deleted"])
        m1 = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(m1["total_subjects"], m0["total_subjects"] - 1)
        self.assertEqual(m1["total_weekly_sessions"], m0["total_weekly_sessions"] - 3)
        self.assertEqual(m1["total_required_periods"], m0["total_required_periods"] - 3)

        # Delete existing sample lab DSA_LAB (1 weekly session x 2 periods = 2 periods)
        r_lab = self.manager.delete_subject("DSA_LAB")
        self.assertTrue(r_lab["deleted"])
        m2 = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(m2["total_subjects"], m1["total_subjects"] - 1)
        self.assertEqual(m2["lab_courses_count"], m1["lab_courses_count"] - 1)
        self.assertEqual(m2["lab_sessions_count"], m1["lab_sessions_count"] - 1)
        self.assertEqual(m2["total_weekly_sessions"], m1["total_weekly_sessions"] - 1)
        self.assertEqual(m2["total_required_periods"], m1["total_required_periods"] - 2)

        # Add a 2-session x 2-period lab and delete it -> sessions -2, periods -4
        self.manager.add_or_update_subject(
            subject_id="NET_LAB",
            name="Networking Lab",
            faculty_id="FAC_02",
            group_id="CSE_3A",
            weekly_sessions=2,
            duration=2,
            room_type="lab",
            required_capacity=55,
            required_resources=["computers"],
        )
        m3 = compute_dashboard_metrics(self.manager.raw_data)
        r_lab2 = self.manager.delete_subject("NET_LAB", group_id="CSE_3A")
        self.assertTrue(r_lab2["deleted"])
        m4 = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(m4["total_weekly_sessions"], m3["total_weekly_sessions"] - 2)
        self.assertEqual(m4["total_required_periods"], m3["total_required_periods"] - 4)

        # Shared entities must remain completely intact (FAC_02 still exists even with 0 subjects!)
        self.assertEqual(self.manager.raw_data["faculty"], orig_faculty)
        self.assertEqual(self.manager.raw_data["rooms"], orig_rooms)
        self.assertEqual(self.manager.raw_data["groups"], orig_groups)
        self.assertEqual(self.manager.raw_data["slots"], orig_slots)
        loads = compute_workload_breakdowns(self.manager.raw_data)
        self.assertEqual(loads["faculty"]["FAC_02"]["sessions"], 0)
        self.assertEqual(loads["faculty"]["FAC_02"]["periods"], 0)

    # ------------------------------------------------------------------------
    # Scenarios 5, 6, 7, 8, 17, 18: Outdated invalidation, regeneration & all 3 modes
    # ------------------------------------------------------------------------
    def test_03_timetable_invalidation_regeneration_and_all_three_modes_after_deletion(self) -> None:
        # Generate initial timetable and store a comparison snapshot
        self.manager.set_bbn_mode(BBN_MODE_TRAINED)
        initial = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(initial.is_valid_and_successful)
        self.assertFalse(self.manager.is_result_outdated())
        self.manager.store["comparison_snapshot"] = {
            "ok": True,
            "config_signature": self.manager.dataset_signature(),
        }
        self.assertFalse(self.manager.is_comparison_outdated())

        # Delete DBMS after timetable generation -> timetable & comparison both outdated
        del_res = self.manager.delete_subject("DBMS", group_id="CSE_3A")
        self.assertTrue(del_res["deleted"])
        self.assertTrue(del_res["timetable_outdated"])
        self.assertTrue(self.manager.is_result_outdated())
        self.assertTrue(self.manager.is_comparison_outdated())
        self.assertIn("Subject DBMS has been deleted", del_res["outdated_message"])
        self.assertIn("outdated", del_res["outdated_message"].lower())

        # Regenerate across all 3 scheduling modes; verify DBMS absent & 0 hard violations
        expected_remaining_ids = {"DSA", "OS", "DSA_LAB", "OS_LAB"}
        prepared = validate_and_prepare_data(self.manager.raw_data, raise_on_error=True)

        for mode in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
            self.manager.set_bbn_mode(mode)
            out = self.manager.generate_or_regenerate_timetable()
            self.assertTrue(out.is_valid_and_successful, f"Mode {mode} failed: {out.user_message}")
            self.assertFalse(self.manager.is_result_outdated())
            self.assertEqual(out.bbn_model_source, mode)
            self.assertEqual(len(out.schedule_result.timetable), 9)  # 12 - 3 DBMS = 9

            scheduled_sub_ids = {a.subject_id for a in out.schedule_result.timetable}
            self.assertNotIn("DBMS", scheduled_sub_ids)
            self.assertEqual(scheduled_sub_ids, expected_remaining_ids)

            audit = validate_timetable(
                out.schedule_result.timetable,
                data=prepared,
                subjects=prepared["subjects"],
            )
            self.assertTrue(audit.is_valid, audit.errors)
            self.assertEqual(len(audit.issues), 0)

    # ------------------------------------------------------------------------
    # Scenarios 13, 14: Nonexistent subject ID & repeated deletion attempts
    # ------------------------------------------------------------------------
    def test_04_nonexistent_and_repeated_deletion_handled_safely(self) -> None:
        r_missing = self.manager.delete_subject("DOES_NOT_EXIST")
        self.assertFalse(r_missing["deleted"])
        self.assertIn("no longer available", r_missing["message"].lower())

        r_empty = self.manager.delete_subject("   ")
        self.assertFalse(r_empty["deleted"])

        r_first = self.manager.delete_subject("OS", group_id="CSE_3B")
        self.assertTrue(r_first["deleted"])
        r_second = self.manager.delete_subject("OS", group_id="CSE_3B")
        self.assertFalse(r_second["deleted"])
        self.assertIn("no longer available", r_second["message"].lower())

        # Pure helper must never mutate caller dictionary
        raw_copy = copy.deepcopy(self.manager.raw_data)
        before_count = len(raw_copy["subjects"])
        pure_res = delete_subject_from_dataset(raw_copy, "DSA")
        self.assertTrue(pure_res["deleted"])
        self.assertEqual(len(raw_copy["subjects"]), before_count)

    # ------------------------------------------------------------------------
    # Scenarios 15, 16, Optional Undo: Delete all subjects, undo, restore sample, check disk & ML files
    # ------------------------------------------------------------------------
    def test_05_delete_all_subjects_undo_restore_and_preserve_disk_and_ml_artifacts(self) -> None:
        protected_files = [
            DEFAULT_SAMPLE_DATA_PATH,
            DEFAULT_TRAIN_CSV,
            DEFAULT_VAL_CSV,
            DEFAULT_TEST_CSV,
            DEFAULT_TRAINED_MODEL_PATH,
            DEFAULT_TRAINING_METADATA_PATH,
            DEFAULT_EVALUATION_METRICS_PATH,
        ]
        before_hashes = {p: _sha256_file(p) for p in protected_files}

        # Delete every single subject one by one down to 0
        all_subs = [
            (s["id"], s["group_id"]) for s in list(self.manager.raw_data["subjects"])
        ]
        for sid, gid in all_subs:
            res = self.manager.delete_subject(sid, group_id=gid)
            self.assertTrue(res["deleted"])

        self.assertEqual(len(self.manager.raw_data["subjects"]), 0)
        m_empty = compute_dashboard_metrics(self.manager.raw_data)
        self.assertEqual(m_empty["total_subjects"], 0)
        self.assertEqual(m_empty["total_weekly_sessions"], 0)
        self.assertEqual(m_empty["total_required_periods"], 0)

        # Undo restores the last deleted subject cleanly & prevents duplicate restore
        undo1 = self.manager.undo_last_subject_deletion()
        self.assertTrue(undo1["restored"])
        self.assertEqual(len(self.manager.raw_data["subjects"]), 1)
        undo2 = self.manager.undo_last_subject_deletion()
        self.assertFalse(undo2["restored"])

        # Reloading sample dataset restores all 5 subjects and clears undo history
        self.manager.delete_subject(all_subs[-1][0], group_id=all_subs[-1][1])
        self.assertIsNotNone(self.manager.store.get("last_deleted_subject"))
        self.manager.load_sample_dataset()
        self.assertEqual(len(self.manager.raw_data["subjects"]), 5)
        self.assertIsNone(self.manager.store.get("last_deleted_subject"))

        # Confirm sample_data.json and ALL ML training/model files are untouched on disk
        after_hashes = {p: _sha256_file(p) for p in protected_files}
        self.assertEqual(before_hashes, after_hashes)

    # ------------------------------------------------------------------------
    # Multi-section same-ID disambiguation on demanding_sample_data.json
    # ------------------------------------------------------------------------
    def test_06_multisection_shared_subject_id_deletes_only_selected_section(self) -> None:
        self.manager.load_custom_dataset(load_data_from_json(DEFAULT_DEMANDING_DATA_PATH))
        aiml_before = [s for s in self.manager.raw_data["subjects"] if s["id"] == "AIML"]
        self.assertEqual(len(aiml_before), 2)

        res = self.manager.delete_subject("AIML", group_id="CSE_5A")
        self.assertTrue(res["deleted"])
        aiml_after = [s for s in self.manager.raw_data["subjects"] if s["id"] == "AIML"]
        self.assertEqual(len(aiml_after), 1)
        self.assertEqual(aiml_after[0]["group_id"], "CSE_5B")

    # ------------------------------------------------------------------------
    # Scenarios 4, 15, 20: Full Streamlit AppTest UI workflow (Add, Cancel, Confirm, Outdated, Undo, Empty)
    # ------------------------------------------------------------------------
    def test_07_streamlit_apptest_full_delete_cancel_confirm_persist_and_empty_state(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py")).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)

        # Navigate to Subjects & Faculty
        sub_page = next(o for o in at.sidebar.radio[0].options if "Subjects" in o)
        gen_page = next(o for o in at.sidebar.radio[0].options if "Generate Timetable" in o)
        dash_page = next(o for o in at.sidebar.radio[0].options if "Overview" in o)
        res_page = next(o for o in at.sidebar.radio[0].options if "Results" in o)

        at.sidebar.radio[0].set_value(sub_page).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)

        # Every sample subject has its own unique Delete button
        del_keys = [b.key for b in at.button if b.key and b.key.startswith("del_sub_")]
        self.assertEqual(len(del_keys), 5)
        self.assertEqual(len(set(del_keys)), 5)

        # Add Computer Networks (CN) for FAC_02 / CSE_3B (3 sessions -> feasible!)
        at.text_input[0].set_value("CN")
        at.text_input[1].set_value("Computer Networks")
        at.selectbox[0].set_value("FAC_02")
        at.selectbox[1].set_value("CSE_3B")
        at.number_input[0].set_value(3)
        at.button(key="FormSubmitter:subject_form-Save Subject").click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 6)

        # Generate timetable while CN is present
        at.sidebar.radio[0].set_value(gen_page).run(timeout=25)
        at.main.button[0].click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(at.session_state["last_outcome"].is_valid_and_successful)
        self.assertEqual(len(at.session_state["last_outcome"].schedule_result.timetable), 15)

        # Return to Subjects & Faculty -> click Delete on CN -> click Cancel -> CN still exists!
        at.sidebar.radio[0].set_value(sub_page).run(timeout=25)
        at.button(key="del_sub_CN__CSE_3B").click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        at.button(key="cancel_delete_subject_btn").click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 6)

        # Click Delete on CN again -> Confirm Delete -> CN deleted & timetable outdated!
        at.button(key="del_sub_CN__CSE_3B").click().run(timeout=25)
        at.button(key="confirm_delete_subject_btn").click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 5)
        self.assertNotIn("CN", [s["id"] for s in at.session_state["raw_data"]["subjects"]])
        self.assertTrue(
            any("Computer Networks (CN) deleted successfully." in s.value for s in at.success)
        )
        self.assertTrue(
            any("Subject CN has been deleted." in w.value for w in at.warning)
        )

        # Navigate across pages -> deletion persists & outdated CSV export is disabled
        at.sidebar.radio[0].set_value(dash_page).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 5)

        at.sidebar.radio[0].set_value(res_page).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(
            any("Outdated Timetable Result" in m.value for m in at.markdown)
        )

        # Regenerate timetable -> CN absent, 12 sessions valid
        at.sidebar.radio[0].set_value(gen_page).run(timeout=25)
        at.main.button[0].click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["last_outcome"].schedule_result.timetable), 12)
        self.assertNotIn("CN", {a.subject_id for a in at.session_state["last_outcome"].schedule_result.timetable})

        # Delete ALL remaining subjects -> verify empty state & disabled generation without crash
        at.sidebar.radio[0].set_value(sub_page).run(timeout=25)
        for key in [
            "del_sub_DSA__CSE_3A",
            "del_sub_DBMS__CSE_3A",
            "del_sub_OS__CSE_3B",
            "del_sub_DSA_LAB__CSE_3A",
            "del_sub_OS_LAB__CSE_3B",
        ]:
            at.button(key=key).click().run(timeout=25)
            at.button(key="confirm_delete_subject_btn").click().run(timeout=25)
            self.assertEqual(len(at.exception), 0, at.exception)

        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 0)
        self.assertTrue(
            any("No subjects or laboratory courses are currently available." in m.value for m in at.markdown)
        )

        # Dashboard and Generate Timetable render cleanly with 0 subjects (generation disabled)
        at.sidebar.radio[0].set_value(dash_page).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        at.sidebar.radio[0].set_value(gen_page).run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertTrue(at.main.button[0].disabled)
        self.assertTrue(at.main.button[1].disabled)

        # Test Undo Last Deletion restores OS_LAB cleanly
        at.sidebar.radio[0].set_value(sub_page).run(timeout=25)
        at.button(key="undo_last_subject_delete_btn").click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        self.assertEqual(len(at.session_state["raw_data"]["subjects"]), 1)

        # Test Extended Benchmark (12 subjects including shared AIML/CN/SE/TOC IDs) renders with 0 duplicate key errors
        bench_btn = next(b for b in at.sidebar.button if "Extended Benchmark" in b.label)
        bench_btn.click().run(timeout=25)
        self.assertEqual(len(at.exception), 0, at.exception)
        del_keys_ext = [b.key for b in at.button if b.key and b.key.startswith("del_sub_")]
        self.assertEqual(len(del_keys_ext), 12)
        self.assertEqual(len(set(del_keys_ext)), 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
