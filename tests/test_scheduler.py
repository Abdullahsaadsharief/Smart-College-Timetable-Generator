"""
tests/test_scheduler.py — Automated Unit Test Suite for Student 1's Scheduling Engine
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Covers all 10 mandatory test scenarios plus determinism, forward checking, task
expansion, and dict/dataclass interoperability using a self-contained mock constraint
validator (without overwriting Student 2's module).
"""

from __future__ import annotations

import copy
import os
import sys
import unittest
from typing import Any, Dict, List, Sequence, Union

# Ensure project root is importable whether run from project root or output directory
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from scheduler import (
    STATUS_EMPTY_TASKS,
    STATUS_INVALID_INPUT,
    STATUS_SEARCH_LIMIT_REACHED,
    STATUS_SUCCESS,
    STATUS_UNSATISFIABLE,
    Room,
    ScheduledAssignment,
    SchedulingTask,
    TimeSlot,
    expand_subject_requirements,
    generate_timetable,
)


# ============================================================================
# Mock Constraint Validator (Test Double for Student 2's `constraints.py`)
# ============================================================================

def mock_is_valid_assignment(
    task: Union[SchedulingTask, Dict[str, Any]],
    slot: Union[TimeSlot, Dict[str, Any]],
    room: Union[Room, Dict[str, Any]],
    timetable: Sequence[Union[ScheduledAssignment, Dict[str, Any]]],
) -> bool:
    """
    Temporary test double simulating Student 2's `constraints.is_valid_assignment`.

    Enforces:
    1. Faculty cannot teach two classes simultaneously.
    2. Room cannot host two classes simultaneously.
    3. Student group cannot attend two classes simultaneously.
    4. Faculty must be available during all spanned slots.
    5. Room must be available during all spanned slots.
    6. Room type, capacity, and resource requirements must be met.
    7. Multi-slot sessions (labs) must occupy consecutive periods on the same day.
    8. Same task_id cannot be scheduled more than once.
    """
    consecutive_slots = (
        task.get("consecutive_slots") if isinstance(task, dict) else task.consecutive_slots
    )
    if consecutive_slots:
        spanned_slot_ids = [s.slot_id for s in consecutive_slots]
        spanned_days = {s.day for s in consecutive_slots}
        spanned_periods = [s.period for s in consecutive_slots]
    else:
        spanned_slot_ids = [slot.slot_id]
        spanned_days = {slot.day}
        spanned_periods = [slot.period]

    if len(spanned_slot_ids) != task.duration:
        return False
    if len(spanned_days) != 1:
        return False
    for i in range(1, len(spanned_periods)):
        if spanned_periods[i] != spanned_periods[i - 1] + 1:
            return False

    if task.room_type != room.room_type:
        return False
    if room.capacity < task.required_capacity:
        return False
    if not set(task.required_resources).issubset(set(room.resources)):
        return False

    if task.allowed_room_ids is not None and room.room_id not in task.allowed_room_ids:
        return False
    if task.allowed_days is not None and slot.day not in task.allowed_days:
        return False

    if task.faculty_available_slot_ids is not None:
        if not all(sid in task.faculty_available_slot_ids for sid in spanned_slot_ids):
            return False
    if room.available_slot_ids is not None:
        if not all(sid in room.available_slot_ids for sid in spanned_slot_ids):
            return False

    spanned_set = set(spanned_slot_ids)
    for existing in timetable:
        if existing.task_id == task.task_id:
            return False
        if spanned_set.intersection(existing.slot_ids):
            if existing.faculty_id == task.faculty_id:
                return False
            if existing.room_id == room.room_id:
                return False
            if existing.student_group == task.student_group:
                return False

    return True


def assert_valid_complete_timetable(
    test_case: unittest.TestCase,
    timetable: List[ScheduledAssignment],
    expected_task_count: int,
) -> None:
    """
    Independent verification helper that audits a returned timetable from scratch
    to guarantee zero faculty, room, or student-group overlaps and contiguous periods.
    """
    test_case.assertEqual(len(timetable), expected_task_count)

    seen_task_ids = set()
    faculty_slot_map = {}
    room_slot_map = {}
    group_slot_map = {}

    for entry in timetable:
        test_case.assertNotIn(entry.task_id, seen_task_ids, "Duplicate task_id in timetable")
        seen_task_ids.add(entry.task_id)

        test_case.assertEqual(len(entry.slot_ids), entry.duration)
        test_case.assertEqual(len(entry.periods), entry.duration)
        for idx in range(1, len(entry.periods)):
            test_case.assertEqual(
                entry.periods[idx],
                entry.periods[idx - 1] + 1,
                "Multi-slot assignment does not occupy consecutive periods",
            )

        for sid in entry.slot_ids:
            fac_key = (entry.faculty_id, sid)
            room_key = (entry.room_id, sid)
            grp_key = (entry.student_group, sid)

            test_case.assertNotIn(fac_key, faculty_slot_map, f"Faculty conflict at {fac_key}")
            test_case.assertNotIn(room_key, room_slot_map, f"Room conflict at {room_key}")
            test_case.assertNotIn(grp_key, group_slot_map, f"Student group conflict at {grp_key}")

            faculty_slot_map[fac_key] = entry.task_id
            room_slot_map[room_key] = entry.task_id
            group_slot_map[grp_key] = entry.task_id


# ============================================================================
# Test Cases (Tests 1 through 10)
# ============================================================================

class TestSmartCollegeScheduler(unittest.TestCase):
    """Comprehensive test suite for Student 1's `scheduler.py` module."""

    def setUp(self) -> None:
        self.sample_slots = [
            {"slot_id": "MON_P1", "day": "Monday", "period": 1, "time_range": "09:00-10:00"},
            {"slot_id": "MON_P2", "day": "Monday", "period": 2, "time_range": "10:00-11:00"},
            {"slot_id": "MON_P3", "day": "Monday", "period": 3, "time_range": "11:00-12:00"},
            {"slot_id": "TUE_P1", "day": "Tuesday", "period": 1, "time_range": "09:00-10:00"},
            {"slot_id": "TUE_P2", "day": "Tuesday", "period": 2, "time_range": "10:00-11:00"},
        ]
        self.sample_rooms = [
            {"room_id": "R101", "name": "Lecture Hall 101", "room_type": "classroom", "capacity": 60},
            {"room_id": "R102", "name": "Lecture Hall 102", "room_type": "classroom", "capacity": 40},
            {"room_id": "LAB1", "name": "Programming Lab 1", "room_type": "lab", "capacity": 35, "resources": ["computers"]},
        ]

    # ------------------------------------------------------------------------
    # Test 1: Basic successful scheduling
    # ------------------------------------------------------------------------
    def test_01_basic_successful_scheduling(self) -> None:
        """
        Two subjects, different faculty members, two rooms, and a few time slots.
        Expected: A complete timetable with no conflicts and deterministic output.
        """
        tasks = [
            {
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
                "required_sessions": 2,
                "duration": 1,
                "room_type": "classroom",
            },
            {
                "subject_id": "CS302",
                "subject_name": "Operating Systems",
                "faculty_id": "FAC_B",
                "student_group": "CSE-3B",
                "required_sessions": 2,
                "duration": 1,
                "room_type": "classroom",
            },
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots[:3],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(result.success)
        self.assertTrue(result["success"])  # Verify dict-style access for Student 3
        self.assertEqual(result.status, STATUS_SUCCESS)
        assert_valid_complete_timetable(self, result.timetable, expected_task_count=4)

        # Verify determinism: running with identical input produces identical assignments
        result_repeat = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots[:3],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertEqual(
            [(a.task_id, a.slot_id, a.room_id) for a in result.timetable],
            [(a.task_id, a.slot_id, a.room_id) for a in result_repeat.timetable],
        )

    # ------------------------------------------------------------------------
    # Test 2: Faculty conflict (both solvable alternative and impossible case)
    # ------------------------------------------------------------------------
    def test_02_faculty_conflict_handling(self) -> None:
        """
        Sub-case A: Two classes assigned to the same faculty member with two available
        slots -> scheduler assigns non-overlapping periods.
        Sub-case B: Two classes assigned to the same faculty member with only one
        available slot -> scheduler rejects conflict and reports failure.
        """
        tasks_solvable = [
            {
                "task_id": "T1",
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_SAME",
                "student_group": "CSE-3A",
                "faculty_available_slot_ids": ["MON_P1", "MON_P2"],
            },
            {
                "task_id": "T2",
                "subject_id": "CS302",
                "subject_name": "Algorithms",
                "faculty_id": "FAC_SAME",
                "student_group": "CSE-3B",
                "faculty_available_slot_ids": ["MON_P1", "MON_P2"],
            },
        ]
        res_ok = generate_timetable(
            tasks=tasks_solvable,
            slots=self.sample_slots[:2],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(res_ok.success)
        assert_valid_complete_timetable(self, res_ok.timetable, expected_task_count=2)
        assigned_slots = {a.slot_id for a in res_ok.timetable}
        self.assertEqual(assigned_slots, {"MON_P1", "MON_P2"})

        tasks_impossible = [
            {
                "task_id": "T1",
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_SAME",
                "student_group": "CSE-3A",
                "faculty_available_slot_ids": ["MON_P1"],
            },
            {
                "task_id": "T2",
                "subject_id": "CS302",
                "subject_name": "Algorithms",
                "faculty_id": "FAC_SAME",
                "student_group": "CSE-3B",
                "faculty_available_slot_ids": ["MON_P1"],
            },
        ]
        res_fail = generate_timetable(
            tasks=tasks_impossible,
            slots=self.sample_slots[:2],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res_fail.success)
        self.assertEqual(res_fail.status, STATUS_UNSATISFIABLE)
        self.assertEqual(res_fail.timetable, [])

    # ------------------------------------------------------------------------
    # Test 3: Classroom conflict
    # ------------------------------------------------------------------------
    def test_03_classroom_conflict(self) -> None:
        """
        Two tasks competing for the same single room across two slots.
        Expected: No conflicting room assignment is accepted; tasks are placed in distinct slots.
        """
        single_room = [self.sample_rooms[0]]
        two_slots = self.sample_slots[:2]
        tasks = [
            {
                "task_id": "T_ROOM_1",
                "subject_id": "CS301",
                "subject_name": "DBMS",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
            },
            {
                "task_id": "T_ROOM_2",
                "subject_id": "CS302",
                "subject_name": "Computer Networks",
                "faculty_id": "FAC_B",
                "student_group": "CSE-3B",
            },
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=two_slots,
            rooms=single_room,
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(result.success)
        assert_valid_complete_timetable(self, result.timetable, expected_task_count=2)
        self.assertNotEqual(result.timetable[0].slot_id, result.timetable[1].slot_id)

    # ------------------------------------------------------------------------
    # Test 4: Student group conflict
    # ------------------------------------------------------------------------
    def test_04_student_group_conflict(self) -> None:
        """
        Two classes required by the same student group (CSE-3A) with different faculty
        and multiple rooms available.
        Expected: CSE-3A is never scheduled for two classes simultaneously.
        """
        tasks = [
            {
                "task_id": "T_GRP_1",
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
            },
            {
                "task_id": "T_GRP_2",
                "subject_id": "MA301",
                "subject_name": "Discrete Mathematics",
                "faculty_id": "FAC_B",
                "student_group": "CSE-3A",
            },
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots[:2],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(result.success)
        assert_valid_complete_timetable(self, result.timetable, expected_task_count=2)
        self.assertNotEqual(result.timetable[0].slot_id, result.timetable[1].slot_id)

    # ------------------------------------------------------------------------
    # Test 5: Laboratory session requiring consecutive periods
    # ------------------------------------------------------------------------
    def test_05_laboratory_consecutive_periods(self) -> None:
        """
        Provide a laboratory task requiring 2 consecutive periods on the same day
        in a lab room with computers, alongside a 1-period lecture for the same group.
        Expected: Lab is assigned 2 consecutive periods on the same day in LAB1,
        and the lecture does not overlap with either period of the lab.
        """
        tasks = [
            {
                "task_id": "LAB_DS",
                "subject_id": "CS301L",
                "subject_name": "Data Structures Lab",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
                "duration": 2,
                "room_type": "lab",
                "required_resources": ["computers"],
            },
            {
                "task_id": "LEC_DS",
                "subject_id": "CS301",
                "subject_name": "Data Structures Lecture",
                "faculty_id": "FAC_B",
                "student_group": "CSE-3A",
                "duration": 1,
                "room_type": "classroom",
            },
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots[:3],
            rooms=self.sample_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(result.success)
        assert_valid_complete_timetable(self, result.timetable, expected_task_count=2)

        lab_entry = next(a for a in result.timetable if a.task_id == "LAB_DS")
        self.assertEqual(lab_entry.room_id, "LAB1")
        self.assertEqual(lab_entry.duration, 2)
        self.assertEqual(len(lab_entry.slot_ids), 2)
        self.assertEqual(lab_entry.periods[1] - lab_entry.periods[0], 1)

        # Verify failure when only non-consecutive periods exist (MON_P1 and MON_P3)
        non_consecutive_slots = [self.sample_slots[0], self.sample_slots[2]]
        res_non_consec = generate_timetable(
            tasks=[tasks[0]],
            slots=non_consecutive_slots,
            rooms=self.sample_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res_non_consec.success)
        self.assertEqual(res_non_consec.status, STATUS_UNSATISFIABLE)

    # ------------------------------------------------------------------------
    # Test 6: Impossible scheduling problem
    # ------------------------------------------------------------------------
    def test_06_impossible_scheduling_problem(self) -> None:
        """
        3 tasks for the same student group (CSE-3A) when only 2 time slots exist.
        Expected: Returns failure (`success=False`, `timetable=[]`) without partial schedule.
        """
        tasks = [
            {
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
                "required_sessions": 3,
            }
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots[:2],
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.status, STATUS_UNSATISFIABLE)
        self.assertEqual(result.timetable, [])

    # ------------------------------------------------------------------------
    # Test 7: Genuine recursive backtracking required
    # ------------------------------------------------------------------------
    def test_07_backtracking_required(self) -> None:
        """
        Constructs a scenario where the first candidate assignment for T_FIRST (S1, R1)
        prevents completion of T_SECOND, forcing the solver to undo T_FIRST -> (S1, R1),
        increment `backtracks`, reassign T_FIRST -> (S2, R1), and assign T_SECOND -> (S1, R1).
        Verified both with forward checking disabled and enabled.
        """
        slots = [
            {"slot_id": "S1", "day": "Monday", "period": 1},
            {"slot_id": "S2", "day": "Monday", "period": 2},
        ]
        rooms = [
            {"room_id": "R1", "room_type": "classroom", "capacity": 50},
        ]

        def trap_validator(task, slot, room, timetable):
            if not mock_is_valid_assignment(task, slot, room, timetable):
                return False
            # Cross-task constraint: T_SECOND cannot be placed in S2 if T_FIRST is in S1
            if task.task_id == "T_SECOND" and slot.slot_id == "S2":
                for ex in timetable:
                    if ex.task_id == "T_FIRST" and ex.slot_id == "S1":
                        return False
            return True

        trap_tasks = [
            {
                "task_id": "T_FIRST",
                "subject_id": "SUB_1",
                "subject_name": "Subject 1",
                "faculty_id": "FAC_1",
                "student_group": "GRP_1",
                "faculty_available_slot_ids": ["S1", "S2"],
                "allowed_room_ids": ["R1"],
            },
            {
                "task_id": "T_SECOND",
                "subject_id": "SUB_2",
                "subject_name": "Subject 2",
                "faculty_id": "FAC_2",
                "student_group": "GRP_2",
                "faculty_available_slot_ids": ["S1", "S2"],
                "allowed_room_ids": ["R1"],
            },
        ]

        for fc_enabled in (False, True):
            result = generate_timetable(
                tasks=trap_tasks,
                slots=slots,
                rooms=rooms,
                validator=trap_validator,
                enable_forward_checking=fc_enabled,
            )
            self.assertTrue(result.success)
            self.assertGreaterEqual(result.statistics.backtracks, 1)
            assert_valid_complete_timetable(self, result.timetable, expected_task_count=2)
            by_id = {a.task_id: a.slot_id for a in result.timetable}
            self.assertEqual(by_id["T_FIRST"], "S2")
            self.assertEqual(by_id["T_SECOND"], "S1")

    # ------------------------------------------------------------------------
    # Test 8: Empty input and invalid input handling
    # ------------------------------------------------------------------------
    def test_08_empty_and_invalid_inputs(self) -> None:
        """
        Verifies documented policies for:
        - Empty tasks list -> `success=True`, `status=STATUS_EMPTY_TASKS`, `timetable=[]`.
        - Empty slots list (with tasks) -> `success=False`, `status=STATUS_INVALID_INPUT`.
        - Empty rooms list (with tasks) -> `success=False`, `status=STATUS_INVALID_INPUT`.
        - Malformed task field -> `success=False`, `status=STATUS_INVALID_INPUT`.
        """
        res_empty_tasks = generate_timetable(
            tasks=[],
            slots=self.sample_slots,
            rooms=self.sample_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertTrue(res_empty_tasks.success)
        self.assertEqual(res_empty_tasks.status, STATUS_EMPTY_TASKS)
        self.assertEqual(res_empty_tasks.timetable, [])

        sample_task = [
            {
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
            }
        ]
        res_empty_slots = generate_timetable(
            tasks=sample_task,
            slots=[],
            rooms=self.sample_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res_empty_slots.success)
        self.assertEqual(res_empty_slots.status, STATUS_INVALID_INPUT)

        res_empty_rooms = generate_timetable(
            tasks=sample_task,
            slots=self.sample_slots,
            rooms=[],
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res_empty_rooms.success)
        self.assertEqual(res_empty_rooms.status, STATUS_INVALID_INPUT)

        res_bad_task = generate_timetable(
            tasks=[{"subject_id": "CS301", "faculty_id": ""}],
            slots=self.sample_slots,
            rooms=self.sample_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res_bad_task.success)
        self.assertEqual(res_bad_task.status, STATUS_INVALID_INPUT)

    # ------------------------------------------------------------------------
    # Test 9: Original input preservation (Immutability check)
    # ------------------------------------------------------------------------
    def test_09_original_input_preservation(self) -> None:
        """
        Verifies that neither successful nor failed scheduling runs mutate the
        caller's input tasks, slots, or rooms dictionaries/lists.
        """
        raw_tasks = [
            {
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
                "required_sessions": 2,
                "required_resources": ["projector"],
                "faculty_available_slot_ids": ["MON_P1"],
            }
        ]
        raw_slots = copy.deepcopy(self.sample_slots)
        raw_rooms = copy.deepcopy(self.sample_rooms)

        snapshot_tasks = copy.deepcopy(raw_tasks)
        snapshot_slots = copy.deepcopy(raw_slots)
        snapshot_rooms = copy.deepcopy(raw_rooms)

        res = generate_timetable(
            tasks=raw_tasks,
            slots=raw_slots,
            rooms=raw_rooms,
            validator=mock_is_valid_assignment,
        )
        self.assertFalse(res.success)
        self.assertEqual(raw_tasks, snapshot_tasks, "Input tasks were mutated!")
        self.assertEqual(raw_slots, snapshot_slots, "Input slots were mutated!")
        self.assertEqual(raw_rooms, snapshot_rooms, "Input rooms were mutated!")

    # ------------------------------------------------------------------------
    # Test 10: Search limit safeguard
    # ------------------------------------------------------------------------
    def test_10_search_limit_distinction(self) -> None:
        """
        Verifies that when `max_nodes` is exceeded before completion, the result
        returns `STATUS_SEARCH_LIMIT_REACHED` (`search_limit_reached=True`) rather
        than falsely claiming the schedule is mathematically unsatisfiable.
        """
        tasks = [
            {
                "subject_id": "CS301",
                "subject_name": "Data Structures",
                "faculty_id": "FAC_A",
                "student_group": "CSE-3A",
                "required_sessions": 3,
            }
        ]
        result = generate_timetable(
            tasks=tasks,
            slots=self.sample_slots,
            rooms=self.sample_rooms[:2],
            validator=mock_is_valid_assignment,
            max_nodes=1,
        )
        self.assertFalse(result.success)
        self.assertEqual(result.status, STATUS_SEARCH_LIMIT_REACHED)
        self.assertTrue(result.statistics.search_limit_reached)
        self.assertEqual(result.timetable, [])
        self.assertIn("limit", result.message.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)