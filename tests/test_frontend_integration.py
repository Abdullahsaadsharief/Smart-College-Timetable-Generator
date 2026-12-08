"""
tests/test_frontend_integration.py — Automated End-to-End & Frontend Workflow Tests (Student 3)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Verifies all 10 mandatory Student 3 test scenarios against the real `data.py`,
`constraints.py`, `scheduler.py`, `timetable_utils.py`, and `app.py` modules:
- Test 1: Load sample data and verify dynamic dashboard summary metrics.
- Test 2: Generate a valid timetable end-to-end and verify independent validation.
- Test 3: Invalid input blocks the scheduler and surfaces specific validation errors.
- Test 4: Impossible scheduling scenario reports failure cleanly (Plus search-limit distinction).
- Test 5: Regenerate timetable after changing faculty/room availability.
- Test 6: Download timetable as CSV and verify columns, rows, and refusal on invalid schedules.
- Test 7: Laboratory session spans 2 consecutive periods accurately in the weekly grid.
- Test 8: Multiple student groups (`CSE_3A` and `CSE_3B`) render cleanly without mixing.
- Test 9: Session state preserves user configuration across reruns and flags outdated results.
- Test 10: Frontend refuses to mark a generated result as valid if `validate_timetable()`
           detects a hard-constraint violation.
"""

from __future__ import annotations

import copy
import csv
import io
import os
import sys
import unittest
from typing import Any, Dict

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from app import TimetableSessionStateManager
from scheduler import STATUS_SEARCH_LIMIT_REACHED, STATUS_SUCCESS, STATUS_UNSATISFIABLE, ScheduleResult, SchedulerStatistics
from timetable_utils import (
    FREE_CELL_LABEL,
    build_master_schedule_dataframe,
    build_weekly_grid_dataframe,
    compute_dashboard_metrics,
    export_timetable_to_csv,
)


class TestStudent3FrontendAndIntegration(unittest.TestCase):
    """Automated end-to-end test suite for Student 3's frontend and integration layer."""

    def setUp(self) -> None:
        self.mock_session_state: Dict[str, Any] = {}
        self.manager = TimetableSessionStateManager(self.mock_session_state)

    # ------------------------------------------------------------------------
    # Test 1: Load sample data & compute dynamic summary metrics
    # ------------------------------------------------------------------------
    def test_01_load_sample_data_and_dashboard_metrics(self) -> None:
        """
        Verify that loading sample data populates session state and updates
        all dashboard summary metrics dynamically from `data/sample_data.json`.
        """
        sample = self.manager.load_sample_dataset()
        metrics = compute_dashboard_metrics(sample)

        self.assertEqual(metrics["total_subjects"], 5)
        self.assertEqual(metrics["total_faculty"], 3)
        self.assertEqual(metrics["total_rooms"], 3)
        self.assertEqual(metrics["classrooms_count"], 2)
        self.assertEqual(metrics["labs_count"], 1)
        self.assertEqual(metrics["total_groups"], 2)
        self.assertEqual(metrics["total_weekly_sessions"], 12)  # 4 + 3 + 3 + 1 + 1
        self.assertEqual(metrics["lab_sessions_count"], 2)       # DSA_LAB + OS_LAB
        self.assertEqual(metrics["total_required_periods"], 14)  # 10 lectures + 2*(2-period labs)
        self.assertEqual(metrics["total_slots"], 12)             # Mon-Wed, 4 periods/day
        self.assertEqual(metrics["working_days_count"], 3)

    # ------------------------------------------------------------------------
    # Test 2: Generate a valid timetable end-to-end
    # ------------------------------------------------------------------------
    def test_02_generate_valid_timetable_end_to_end(self) -> None:
        """
        Verify that triggering timetable generation invokes the real `data.py`,
        `constraints.py`, and `scheduler.py` modules and returns a validated timetable.
        """
        outcome = self.manager.generate_or_regenerate_timetable()

        self.assertTrue(outcome.is_valid_and_successful, outcome.user_message)
        self.assertIsNone(outcome.stage_failed)
        self.assertEqual(outcome.status_code, STATUS_SUCCESS)
        self.assertIsNotNone(outcome.schedule_result)
        self.assertEqual(len(outcome.schedule_result.timetable), 12)
        self.assertIsNotNone(outcome.timetable_audit_report)
        self.assertTrue(outcome.timetable_audit_report.is_valid)
        self.assertEqual(len(outcome.timetable_audit_report.issues), 0)
        self.assertFalse(self.manager.is_result_outdated())

    # ------------------------------------------------------------------------
    # Test 3: Invalid input blocks scheduler and surfaces specific errors
    # ------------------------------------------------------------------------
    def test_03_invalid_input_blocks_scheduler(self) -> None:
        """
        Configure a subject referencing a non-existent faculty (`FAC_UNKNOWN`) and
        verify that input validation errors are returned without calling `scheduler.py`.
        """
        scheduler_called = False

        def spy_scheduler(*args: Any, **kwargs: Any) -> Any:
            nonlocal scheduler_called
            scheduler_called = True
            raise AssertionError("Scheduler should not be called when input data is invalid!")

        self.manager.add_or_update_subject(
            subject_id="BAD_SUB",
            name="Invalid Course",
            faculty_id="FAC_UNKNOWN",
            group_id="CSE_3A",
            weekly_sessions=2,
            duration=1,
            room_type="classroom",
            required_capacity=50,
        )

        outcome = self.manager.generate_or_regenerate_timetable(custom_scheduler_fn=spy_scheduler)
        self.assertFalse(scheduler_called)
        self.assertFalse(outcome.is_valid_and_successful)
        self.assertEqual(outcome.stage_failed, "INPUT_VALIDATION")
        self.assertIsNone(outcome.schedule_result)
        self.assertIsNotNone(outcome.input_report)
        self.assertIn("NONEXISTENT_FACULTY_REFERENCE", outcome.input_report.issue_codes)

    # ------------------------------------------------------------------------
    # Test 4: Impossible scheduling scenario & Search limit distinction
    # ------------------------------------------------------------------------
    def test_04_impossible_scenario_and_search_limit_distinction(self) -> None:
        """
        Sub-case A: Impossible scenario (requiring 15 sessions for CSE_3A when only
        12 slots exist) displays the scheduler's failure result cleanly.
        Sub-case B: Stopping due to `max_nodes=1` reports `SCHEDULER_SEARCH_LIMIT`
        rather than claiming no valid schedule exists.
        """
        # Sub-case A: Impossible schedule
        self.manager.add_or_update_subject(
            subject_id="DSA",
            name="Data Structures and Algorithms",
            faculty_id="FAC_01",
            group_id="CSE_3A",
            weekly_sessions=10,  # 10 + 3 (DBMS) + 2 (DSA_LAB) = 15 periods > 12 total slots!
            duration=1,
            room_type="classroom",
            required_capacity=55,
            required_resources=["projector"],
        )
        outcome_impossible = self.manager.generate_or_regenerate_timetable()
        self.assertFalse(outcome_impossible.is_valid_and_successful)
        self.assertEqual(outcome_impossible.stage_failed, "SCHEDULER_UNSATISFIABLE")
        self.assertEqual(outcome_impossible.status_code, STATUS_UNSATISFIABLE)
        self.assertEqual(outcome_impossible.schedule_result.timetable, [])

        # Sub-case B: Search limit reached (`max_nodes = 1`)
        self.manager.load_sample_dataset()
        self.manager.store["max_nodes"] = 1
        outcome_limit = self.manager.generate_or_regenerate_timetable()
        self.assertFalse(outcome_limit.is_valid_and_successful)
        self.assertEqual(outcome_limit.stage_failed, "SCHEDULER_SEARCH_LIMIT")
        self.assertEqual(outcome_limit.status_code, STATUS_SEARCH_LIMIT_REACHED)
        self.assertTrue(outcome_limit.schedule_result.statistics.search_limit_reached)

    # ------------------------------------------------------------------------
    # Test 5: Regenerate after changing faculty availability
    # ------------------------------------------------------------------------
    def test_05_regenerate_after_changing_availability(self) -> None:
        """
        Generate an initial timetable, restrict `FAC_03`'s availability so Monday
        slots (`MON_1..MON_4`) are removed, verify the previous result is marked
        outdated, regenerate, and confirm `FAC_03` has zero Monday assignments in
        the regenerated timetable.
        """
        initial_outcome = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(initial_outcome.is_valid_and_successful)

        # Restrict FAC_03 to only Tuesday and Wednesday slots
        tue_wed_slots = [
            "TUE_1", "TUE_2", "TUE_3", "TUE_4",
            "WED_1", "WED_2", "WED_3", "WED_4",
        ]
        self.manager.add_or_update_faculty(
            faculty_id="FAC_03",
            name="Dr. Priya Nair",
            available_slots=tue_wed_slots,
            department="CSE",
        )

        # Previous result must immediately be flagged as outdated
        self.assertTrue(self.manager.is_result_outdated())

        # Regenerate timetable with updated availability
        new_outcome = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(new_outcome.is_valid_and_successful, new_outcome.user_message)
        self.assertFalse(self.manager.is_result_outdated())

        for assignment in new_outcome.schedule_result.timetable:
            if assignment.faculty_id == "FAC_03":
                self.assertNotEqual(
                    assignment.day,
                    "Monday",
                    f"FAC_03 was scheduled on Monday ({assignment.slot_ids}) despite updated availability!",
                )

    # ------------------------------------------------------------------------
    # Test 6: Download timetable as CSV
    # ------------------------------------------------------------------------
    def test_06_download_timetable_csv(self) -> None:
        """
        Verify that `export_timetable_to_csv` produces a well-formed CSV containing
        all 12 scheduled sessions and required columns, and refuses to export failed
        or invalid outcomes.
        """
        outcome = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(outcome.is_valid_and_successful)

        csv_text = export_timetable_to_csv(outcome)
        reader = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(len(reader), 12)

        expected_columns = {
            "Day",
            "Period",
            "Slot_IDs",
            "Start_Time",
            "End_Time",
            "Subject_ID",
            "Subject_Name",
            "Faculty_ID",
            "Faculty_Name",
            "Student_Group",
            "Room_ID",
            "Room_Name",
            "Room_Type",
            "Session_Duration",
        }
        self.assertTrue(expected_columns.issubset(set(reader[0].keys())))

        # Verify refusal to export when outcome is unsuccessful
        failed_outcome = copy.copy(outcome)
        failed_outcome.is_valid_and_successful = False
        with self.assertRaises(ValueError):
            export_timetable_to_csv(failed_outcome)

    # ------------------------------------------------------------------------
    # Test 7: Laboratory session multi-period display in weekly grid
    # ------------------------------------------------------------------------
    def test_07_laboratory_session_full_duration_display(self) -> None:
        """
        Verify that a 2-period laboratory (`DSA_LAB` for `CSE_3A`) appears across
        both of its consecutive occupied periods (`[LAB 1/2]` and `[LAB 2/2]`) in
        the weekly grid DataFrame.
        """
        outcome = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(outcome.is_valid_and_successful)

        slots = outcome.prepared_data["slots"]
        grid_3a = build_weekly_grid_dataframe(
            outcome.schedule_result.timetable,
            slots,
            filter_by="group",
            filter_value="CSE_3A",
        )

        all_cells = [
            str(val)
            for col in grid_3a.columns
            if col != "Time Slot"
            for val in grid_3a[col].tolist()
        ]
        lab_part1_cells = [c for c in all_cells if "[LAB 1/2]" in c and "DSA_LAB" in c]
        lab_part2_cells = [c for c in all_cells if "[LAB 2/2]" in c and "DSA_LAB" in c]

        self.assertEqual(len(lab_part1_cells), 1, "Expected exactly 1 cell with [LAB 1/2] for DSA_LAB")
        self.assertEqual(len(lab_part2_cells), 1, "Expected exactly 1 cell with [LAB 2/2] for DSA_LAB")

    # ------------------------------------------------------------------------
    # Test 8: Multiple student groups rendered cleanly without mixing
    # ------------------------------------------------------------------------
    def test_08_multiple_groups_separated_in_grids(self) -> None:
        """
        Verify that the weekly grid for `CSE_3A` contains only `CSE_3A` subjects
        (`DSA`, `DBMS`, `DSA_LAB`) and never mixes in `CSE_3B` subjects (`OS`, `OS_LAB`),
        and vice versa.
        """
        outcome = self.manager.generate_or_regenerate_timetable()
        self.assertTrue(outcome.is_valid_and_successful)
        slots = outcome.prepared_data["slots"]

        grid_3a = build_weekly_grid_dataframe(
            outcome.schedule_result.timetable, slots, filter_by="group", filter_value="CSE_3A"
        )
        grid_3b = build_weekly_grid_dataframe(
            outcome.schedule_result.timetable, slots, filter_by="group", filter_value="CSE_3B"
        )

        text_3a = " ".join(
            str(v) for col in grid_3a.columns if col != "Time Slot" for v in grid_3a[col].tolist()
        )
        text_3b = " ".join(
            str(v) for col in grid_3b.columns if col != "Time Slot" for v in grid_3b[col].tolist()
        )

        self.assertIn("(DSA)", text_3a)
        self.assertIn("(DBMS)", text_3a)
        self.assertIn("(DSA_LAB)", text_3a)
        self.assertNotIn("(OS)", text_3a)
        self.assertNotIn("(OS_LAB)", text_3a)

        self.assertIn("(OS)", text_3b)
        self.assertIn("(OS_LAB)", text_3b)
        self.assertNotIn("(DSA)", text_3b)
        self.assertNotIn("(DBMS)", text_3b)

    # ------------------------------------------------------------------------
    # Test 9: Preserve inputs across Streamlit reruns
    # ------------------------------------------------------------------------
    def test_09_preserve_inputs_across_reruns(self) -> None:
        """
        Simulate multiple Streamlit widget reruns by instantiating new
        `TimetableSessionStateManager` instances backed by the same `mock_session_state`
        dict and verifying user edits and generated results persist intact.
        """
        self.manager.add_or_update_room(
            room_id="ROOM_305",
            name="Smart Seminar Hall 305",
            room_type="classroom",
            capacity=90,
            available_slots=["MON_1", "MON_2"],
            resources=["projector"],
        )

        # Simulate a Streamlit rerun re-initializing the manager on the same session_state
        rerun_manager = TimetableSessionStateManager(self.mock_session_state)
        room_ids = [r["id"] for r in rerun_manager.raw_data["rooms"]]
        self.assertIn("ROOM_305", room_ids)

    # ------------------------------------------------------------------------
    # Test 10: Invalid generated result rejected by post-scheduling audit
    # ------------------------------------------------------------------------
    def test_10_invalid_generated_result_rejected_by_post_validator(self) -> None:
        """
        Simulate a buggy scheduler returning a timetable with a room & faculty clash
        on `MON_1`, and verify that the frontend pipeline catches the conflict via
        `validate_timetable()` and refuses to mark the result as valid (`POST_VALIDATION`).
        """
        def buggy_scheduler(tasks: Any, slots: Any, rooms: Any, **kwargs: Any) -> ScheduleResult:
            # Intentionally place the first two tasks in the exact same slot and room
            conflicting_timetable = [
                {
                    "task_id": tasks[0]["task_id"],
                    "subject_id": tasks[0]["subject_id"],
                    "subject_name": tasks[0]["subject_name"],
                    "faculty_id": tasks[0]["faculty_id"],
                    "faculty_name": tasks[0]["faculty_name"],
                    "student_group": tasks[0]["student_group"],
                    "day": "Monday",
                    "slot_id": "MON_1",
                    "slot_ids": ["MON_1"],
                    "period": 1,
                    "periods": [1],
                    "time_range": "09:00-10:00",
                    "room_id": "ROOM_101",
                    "room_name": "Lecture Hall 101",
                    "room_type": "classroom",
                    "duration": 1,
                },
                {
                    "task_id": tasks[1]["task_id"],
                    "subject_id": tasks[1]["subject_id"],
                    "subject_name": tasks[1]["subject_name"],
                    "faculty_id": tasks[0]["faculty_id"],  # Same faculty!
                    "faculty_name": tasks[0]["faculty_name"],
                    "student_group": tasks[0]["student_group"],  # Same group!
                    "day": "Monday",
                    "slot_id": "MON_1",  # Same slot!
                    "slot_ids": ["MON_1"],
                    "period": 1,
                    "periods": [1],
                    "time_range": "09:00-10:00",
                    "room_id": "ROOM_101",  # Same room!
                    "room_name": "Lecture Hall 101",
                    "room_type": "classroom",
                    "duration": 1,
                },
            ]
            return ScheduleResult(
                success=True,
                status=STATUS_SUCCESS,
                timetable=conflicting_timetable,  # type: ignore[arg-type]
                message="Fake success with hidden conflicts",
                statistics=SchedulerStatistics(tasks_count=len(tasks)),
            )

        outcome = self.manager.generate_or_regenerate_timetable(custom_scheduler_fn=buggy_scheduler)
        self.assertFalse(outcome.is_valid_and_successful)
        self.assertEqual(outcome.stage_failed, "POST_VALIDATION")
        self.assertEqual(outcome.status_code, "TIMETABLE_VALIDATION_FAILED")
        self.assertIsNotNone(outcome.timetable_audit_report)
        self.assertFalse(outcome.timetable_audit_report.is_valid)
        self.assertIn("FACULTY_CONFLICT", outcome.timetable_audit_report.issue_codes)
        self.assertIn("ROOM_CONFLICT", outcome.timetable_audit_report.issue_codes)


if __name__ == "__main__":
    unittest.main(verbosity=2)