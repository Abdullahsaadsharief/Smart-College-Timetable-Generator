"""
tests/test_constraints.py — Automated Unit & Integration Test Suite for Student 2
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Covers all 17 mandatory test scenarios specified in Student 2's requirements:
- Test 1: Available faculty
- Test 2: Unavailable faculty
- Test 3: Faculty conflict
- Test 4: Classroom conflict
- Test 5: Different classrooms (valid simultaneous classes)
- Test 6: Student-group conflict
- Test 7: Insufficient classroom capacity
- Test 8: Incorrect room type
- Test 9: Valid laboratory session (2 consecutive periods)
- Test 10: Non-consecutive laboratory periods
- Test 11: Duplicate session detection
- Test 12: Missing weekly sessions detection
- Test 13: Invalid input (non-existent faculty reference)
- Test 14: Invalid time slot (malformed or end <= start)
- Test 15: Multiple overlapping periods (conflict during second period of multi-slot class)
- Test 16: Validator does not mutate state
- Test 17: Entire timetable validation (detects multiple simultaneous conflicts in one pass)
- Test 18: End-to-end integration with `data.py` (`sample_data.json`) and Student 1's `scheduler.py`
"""

from __future__ import annotations

import copy
import os
import sys
import unittest
from typing import Any, Dict, List

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from constraints import (
    check_faculty_availability,
    check_group_conflict,
    check_lab_constraints,
    check_room_availability,
    check_subject_session_allocation,
    is_valid_assignment,
    validate_input_data,
    validate_timetable,
)
from data import (
    load_sample_data,
    validate_and_prepare_data,
)


class TestConstraintsAndDataManagement(unittest.TestCase):
    """Comprehensive automated test suite for `constraints.py` and `data.py`."""

    def setUp(self) -> None:
        """Creates a clean baseline dataset for each test."""
        self.base_data: Dict[str, Any] = {
            "groups": [
                {"id": "CSE_3A", "name": "CSE Sem 3 Sec A", "size": 60},
                {"id": "CSE_3B", "name": "CSE Sem 3 Sec B", "size": 50},
            ],
            "slots": [
                {"id": "MON_1", "day": "Monday", "period": 1, "start": "09:00", "end": "10:00"},
                {"id": "MON_2", "day": "Monday", "period": 2, "start": "10:00", "end": "11:00"},
                {"id": "MON_3", "day": "Monday", "period": 3, "start": "11:00", "end": "12:00"},
                {"id": "TUE_1", "day": "Tuesday", "period": 1, "start": "09:00", "end": "10:00"},
                {"id": "TUE_2", "day": "Tuesday", "period": 2, "start": "10:00", "end": "11:00"},
            ],
            "rooms": [
                {
                    "id": "ROOM_101",
                    "name": "Room 101",
                    "type": "classroom",
                    "capacity": 70,
                    "resources": ["projector"],
                    "available_slots": ["MON_1", "MON_2", "MON_3", "TUE_1", "TUE_2"],
                },
                {
                    "id": "ROOM_102",
                    "name": "Room 102",
                    "type": "classroom",
                    "capacity": 40,
                    "resources": ["projector"],
                    "available_slots": ["MON_1", "MON_2", "MON_3", "TUE_1", "TUE_2"],
                },
                {
                    "id": "LAB_201",
                    "name": "Programming Lab 201",
                    "type": "lab",
                    "capacity": 60,
                    "resources": ["computers", "projector"],
                    "available_slots": ["MON_1", "MON_2", "MON_3", "TUE_1", "TUE_2"],
                },
            ],
            "faculty": [
                {
                    "id": "FAC_01",
                    "name": "Faculty A",
                    "available_slots": ["MON_1", "MON_2", "TUE_1"],
                },
                {
                    "id": "FAC_02",
                    "name": "Faculty B",
                    "available_slots": ["MON_1", "MON_2", "MON_3", "TUE_1", "TUE_2"],
                },
            ],
            "subjects": [
                {
                    "id": "DSA",
                    "name": "Data Structures",
                    "faculty_id": "FAC_01",
                    "group_id": "CSE_3A",
                    "weekly_sessions": 4,
                    "duration": 1,
                    "room_type": "classroom",
                    "required_capacity": 60,
                },
                {
                    "id": "DBMS",
                    "name": "Database Management Systems",
                    "faculty_id": "FAC_02",
                    "group_id": "CSE_3B",
                    "weekly_sessions": 3,
                    "duration": 1,
                    "room_type": "classroom",
                    "required_capacity": 40,
                },
                {
                    "id": "DSA_LAB",
                    "name": "Data Structures Lab",
                    "faculty_id": "FAC_01",
                    "group_id": "CSE_3A",
                    "weekly_sessions": 1,
                    "duration": 2,
                    "room_type": "lab",
                    "required_capacity": 55,
                    "required_resources": ["computers"],
                },
            ],
        }

        self.dsa_task = {
            "id": "DSA_LECTURE_1",
            "subject_id": "DSA",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "duration": 1,
            "required_room_type": "classroom",
            "required_capacity": 60,
        }

    def test_01_available_faculty(self) -> None:
        slot = self.base_data["slots"][0]
        room = self.base_data["rooms"][0]
        timetable: List[Dict[str, Any]] = []
        self.assertTrue(check_faculty_availability(self.dsa_task, slot, timetable, self.base_data))
        self.assertTrue(is_valid_assignment(self.dsa_task, slot, room, timetable, self.base_data))

    def test_02_unavailable_faculty(self) -> None:
        slot_mon3 = self.base_data["slots"][2]
        room = self.base_data["rooms"][0]
        timetable: List[Dict[str, Any]] = []
        self.assertFalse(check_faculty_availability(self.dsa_task, slot_mon3, timetable, self.base_data))
        self.assertFalse(is_valid_assignment(self.dsa_task, slot_mon3, room, timetable, self.base_data))

    def test_03_faculty_conflict(self) -> None:
        slot_mon1 = self.base_data["slots"][0]
        room_101 = self.base_data["rooms"][0]
        room_102 = {**self.base_data["rooms"][1], "capacity": 70}
        existing_timetable = [
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": room_101["id"],
                "duration": 1,
            }
        ]
        second_task_same_faculty = {
            "id": "ALGO_LECTURE_1",
            "subject_id": "ALGO",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3B",
            "duration": 1,
            "required_room_type": "classroom",
            "required_capacity": 50,
        }
        self.assertFalse(
            check_faculty_availability(second_task_same_faculty, slot_mon1, existing_timetable, self.base_data)
        )
        self.assertFalse(
            is_valid_assignment(second_task_same_faculty, slot_mon1, room_102, existing_timetable, self.base_data)
        )

    def test_04_classroom_conflict(self) -> None:
        slot_mon1 = self.base_data["slots"][0]
        room_101 = self.base_data["rooms"][0]
        existing_timetable = [
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
            }
        ]
        second_task = {
            "id": "DBMS_LECTURE_1",
            "subject_id": "DBMS",
            "faculty_id": "FAC_02",
            "group_id": "CSE_3B",
            "duration": 1,
            "required_room_type": "classroom",
            "required_capacity": 40,
        }
        self.assertFalse(
            check_room_availability(second_task, slot_mon1, room_101, existing_timetable, self.base_data)
        )
        self.assertFalse(
            is_valid_assignment(second_task, slot_mon1, room_101, existing_timetable, self.base_data)
        )

    def test_05_different_classrooms_simultaneous_valid(self) -> None:
        slot_mon1 = self.base_data["slots"][0]
        room_101 = self.base_data["rooms"][0]
        room_102 = self.base_data["rooms"][1]
        timetable: List[Dict[str, Any]] = []
        self.assertTrue(is_valid_assignment(self.dsa_task, slot_mon1, room_101, timetable, self.base_data))
        timetable.append(
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
            }
        )
        dbms_task_sec_b = {
            "id": "DBMS_LECTURE_1",
            "subject_id": "DBMS",
            "faculty_id": "FAC_02",
            "group_id": "CSE_3B",
            "duration": 1,
            "required_room_type": "classroom",
            "required_capacity": 40,
        }
        self.assertTrue(is_valid_assignment(dbms_task_sec_b, slot_mon1, room_102, timetable, self.base_data))

    def test_06_student_group_conflict(self) -> None:
        slot_mon1 = self.base_data["slots"][0]
        room_102 = self.base_data["rooms"][1]
        existing_timetable = [
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
            }
        ]
        same_group_task = {
            "id": "DBMS_LECTURE_1",
            "subject_id": "DBMS",
            "faculty_id": "FAC_02",
            "group_id": "CSE_3A",
            "duration": 1,
            "required_room_type": "classroom",
            "required_capacity": 35,
        }
        self.assertFalse(check_group_conflict(same_group_task, slot_mon1, existing_timetable, self.base_data))
        self.assertFalse(is_valid_assignment(same_group_task, slot_mon1, room_102, existing_timetable, self.base_data))

    def test_07_insufficient_classroom_capacity(self) -> None:
        slot_mon1 = self.base_data["slots"][0]
        room_102_cap40 = self.base_data["rooms"][1]
        self.assertFalse(check_room_availability(self.dsa_task, slot_mon1, room_102_cap40, [], self.base_data))
        self.assertFalse(is_valid_assignment(self.dsa_task, slot_mon1, room_102_cap40, [], self.base_data))

    def test_08_incorrect_room_type(self) -> None:
        lab_task = {
            "id": "DSA_LAB_1",
            "subject_id": "DSA_LAB",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "duration": 2,
            "required_room_type": "lab",
            "required_capacity": 55,
            "required_resources": ["computers"],
        }
        consec_slots = [self.base_data["slots"][0], self.base_data["slots"][1]]
        normal_classroom = self.base_data["rooms"][0]
        self.assertFalse(check_room_availability(lab_task, consec_slots, normal_classroom, [], self.base_data))
        self.assertFalse(check_lab_constraints(lab_task, consec_slots, normal_classroom, [], self.base_data))
        self.assertFalse(is_valid_assignment(lab_task, consec_slots, normal_classroom, [], self.base_data))

    def test_09_valid_laboratory_session(self) -> None:
        lab_task = {
            "id": "DSA_LAB_1",
            "subject_id": "DSA_LAB",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "duration": 2,
            "required_room_type": "lab",
            "required_capacity": 55,
            "required_resources": ["computers"],
        }
        consec_slots = [self.base_data["slots"][0], self.base_data["slots"][1]]
        lab_room = self.base_data["rooms"][2]
        self.assertTrue(check_lab_constraints(lab_task, consec_slots, lab_room, [], self.base_data))
        self.assertTrue(is_valid_assignment(lab_task, consec_slots, lab_room, [], self.base_data))
        self.assertTrue(is_valid_assignment(lab_task, self.base_data["slots"][0], lab_room, [], self.base_data))

    def test_10_non_consecutive_laboratory_periods(self) -> None:
        lab_task = {
            "id": "DSA_LAB_1",
            "subject_id": "DSA_LAB",
            "faculty_id": "FAC_02",
            "group_id": "CSE_3A",
            "duration": 2,
            "required_room_type": "lab",
            "required_capacity": 55,
            "required_resources": ["computers"],
        }
        lab_room = self.base_data["rooms"][2]
        gapped_slots = [self.base_data["slots"][0], self.base_data["slots"][2]]
        self.assertFalse(check_lab_constraints(lab_task, gapped_slots, lab_room, [], self.base_data))
        self.assertFalse(is_valid_assignment(lab_task, gapped_slots, lab_room, [], self.base_data))

        cross_day_slots = [self.base_data["slots"][2], self.base_data["slots"][3]]
        self.assertFalse(check_lab_constraints(lab_task, cross_day_slots, lab_room, [], self.base_data))
        self.assertFalse(is_valid_assignment(lab_task, cross_day_slots, lab_room, [], self.base_data))

    def test_11_duplicate_session_detection(self) -> None:
        entry_1 = {
            "id": "DSA_LECTURE_1",
            "subject_id": "DSA",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "slot_id": "MON_1",
            "room_id": "ROOM_101",
            "duration": 1,
        }
        entry_1_dup = {
            "id": "DSA_LECTURE_1",
            "subject_id": "DSA",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "slot_id": "MON_2",
            "room_id": "ROOM_101",
            "duration": 1,
        }
        self.assertFalse(
            is_valid_assignment(
                self.dsa_task,
                self.base_data["slots"][1],
                self.base_data["rooms"][0],
                [entry_1],
                self.base_data,
            )
        )
        report = validate_timetable([entry_1, entry_1_dup], self.base_data)
        self.assertFalse(report.is_valid)
        self.assertIn("DUPLICATE_SESSION", report.issue_codes)

    def test_12_missing_weekly_sessions(self) -> None:
        partial_timetable = [
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
            },
            {
                "id": "DSA_LECTURE_2",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_2",
                "room_id": "ROOM_101",
                "duration": 1,
            },
            {
                "id": "DSA_LECTURE_3",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "TUE_1",
                "room_id": "ROOM_101",
                "duration": 1,
            },
        ]
        dsa_only_subject = [self.base_data["subjects"][0]]
        alloc_issues = check_subject_session_allocation(partial_timetable, dsa_only_subject)
        self.assertEqual(len(alloc_issues), 1)
        self.assertEqual(alloc_issues[0].code, "MISSING_SESSIONS")

        report = validate_timetable(partial_timetable, self.base_data, subjects=dsa_only_subject)
        self.assertFalse(report.is_valid)
        self.assertIn("MISSING_SESSIONS", report.issue_codes)

    def test_13_invalid_input_nonexistent_faculty(self) -> None:
        bad_data = copy.deepcopy(self.base_data)
        bad_data["subjects"][0]["faculty_id"] = "FAC_99"
        report = validate_input_data(bad_data)
        self.assertFalse(report.is_valid)
        self.assertIn("NONEXISTENT_FACULTY_REFERENCE", report.issue_codes)
        self.assertTrue(any("FAC_99" in err and "does not exist" in err for err in report.errors))

    def test_14_invalid_time_slot(self) -> None:
        bad_order_data = copy.deepcopy(self.base_data)
        bad_order_data["slots"][0]["start"] = "10:00"
        bad_order_data["slots"][0]["end"] = "09:00"
        report_order = validate_input_data(bad_order_data)
        self.assertFalse(report_order.is_valid)
        self.assertIn("INVALID_SLOT_TIME_ORDER", report_order.issue_codes)

        bad_format_data = copy.deepcopy(self.base_data)
        bad_format_data["slots"][0]["start"] = "25:99"
        report_format = validate_input_data(bad_format_data)
        self.assertFalse(report_format.is_valid)
        self.assertIn("INVALID_SLOT_TIME_FORMAT", report_format.issue_codes)

    def test_15_multiple_overlapping_periods_later_slot_conflict(self) -> None:
        lab_task = {
            "id": "DSA_LAB_1",
            "subject_id": "DSA_LAB",
            "faculty_id": "FAC_01",
            "group_id": "CSE_3A",
            "duration": 2,
            "required_room_type": "lab",
            "required_capacity": 55,
            "required_resources": ["computers"],
        }
        consec_slots = [self.base_data["slots"][0], self.base_data["slots"][1]]
        lab_room = self.base_data["rooms"][2]
        existing_in_second_period = [
            {
                "id": "DBMS_LECTURE_1",
                "subject_id": "DBMS",
                "faculty_id": "FAC_02",
                "group_id": "CSE_3A",
                "slot_id": "MON_2",
                "room_id": "ROOM_101",
                "duration": 1,
            }
        ]
        self.assertFalse(
            check_group_conflict(lab_task, consec_slots, existing_in_second_period, self.base_data)
        )
        self.assertFalse(
            is_valid_assignment(lab_task, consec_slots, lab_room, existing_in_second_period, self.base_data)
        )

    def test_16_validator_does_not_mutate_state(self) -> None:
        timetable = [
            {
                "id": "DSA_LECTURE_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
            }
        ]
        task_copy = copy.deepcopy(self.dsa_task)
        slot_copy = copy.deepcopy(self.base_data["slots"][1])
        room_copy = copy.deepcopy(self.base_data["rooms"][0])
        data_copy = copy.deepcopy(self.base_data)

        snap_timetable = copy.deepcopy(timetable)
        snap_task = copy.deepcopy(task_copy)
        snap_slot = copy.deepcopy(slot_copy)
        snap_room = copy.deepcopy(room_copy)
        snap_data = copy.deepcopy(data_copy)

        _ = is_valid_assignment(task_copy, slot_copy, room_copy, timetable, data_copy)
        _ = validate_timetable(timetable, data_copy)
        _ = validate_input_data(data_copy)
        _ = validate_and_prepare_data(data_copy)

        self.assertEqual(timetable, snap_timetable, "Timetable was mutated!")
        self.assertEqual(task_copy, snap_task, "Task was mutated!")
        self.assertEqual(slot_copy, snap_slot, "Slot was mutated!")
        self.assertEqual(room_copy, snap_room, "Room was mutated!")
        self.assertEqual(data_copy, snap_data, "Data dictionary was mutated!")

    def test_17_entire_timetable_validation_multiple_conflicts(self) -> None:
        flawed_timetable = [
            {
                "id": "DSA_1",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
                "required_capacity": 60,
            },
            {
                "id": "DSA_2_CLASH",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_1",
                "room_id": "ROOM_101",
                "duration": 1,
                "required_capacity": 60,
            },
            {
                "id": "DSA_3_SMALL_ROOM",
                "subject_id": "DSA",
                "faculty_id": "FAC_01",
                "group_id": "CSE_3A",
                "slot_id": "MON_2",
                "room_id": "ROOM_102",
                "duration": 1,
                "required_capacity": 60,
            },
            {
                "id": "LAB_NON_CONSEC",
                "subject_id": "DSA_LAB",
                "faculty_id": "FAC_02",
                "group_id": "CSE_3B",
                "slot_ids": ["MON_1", "MON_3"],
                "room_id": "LAB_201",
                "duration": 2,
                "required_room_type": "lab",
            },
        ]

        report = validate_timetable(flawed_timetable, self.base_data)
        self.assertFalse(report.is_valid)
        codes = set(report.issue_codes)

        self.assertIn("FACULTY_CONFLICT", codes)
        self.assertIn("ROOM_CONFLICT", codes)
        self.assertIn("GROUP_CONFLICT", codes)
        self.assertIn("INSUFFICIENT_CAPACITY", codes)
        self.assertIn("NON_CONSECUTIVE_SLOTS", codes)
        self.assertIn("MISSING_SESSIONS", codes)

    def test_18_integration_with_student1_scheduler_and_sample_data(self) -> None:
        from scheduler import generate_timetable

        raw_sample = load_sample_data()
        prepared = validate_and_prepare_data(raw_sample)
        self.assertTrue(prepared["is_valid"], f"Sample data invalid: {prepared['errors']}")

        schedule_result = generate_timetable(
            tasks=prepared["tasks"],
            slots=prepared["slots"],
            rooms=prepared["rooms"],
            validator=is_valid_assignment,
        )
        self.assertTrue(schedule_result.success, f"Scheduler failed: {schedule_result.message}")

        audit_report = validate_timetable(
            schedule_result.timetable,
            data=prepared,
            subjects=prepared["subjects"],
        )
        self.assertTrue(
            audit_report.is_valid,
            f"Generated timetable failed independent validation: {audit_report.errors}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)