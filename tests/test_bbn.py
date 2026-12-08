"""
tests/test_bbn.py — Unit & Integration Tests for the Bayesian Belief Network (BBN)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Verifies:
1. All BBN Conditional Probability Tables (CPTs) and marginalized posterior
   distributions contain valid probabilities in [0, 1] summing to 1.0.
2. Evidence discretization (TimeOfDay, SessionType, GroupLoad, FacultyLoad) and
   multi-period laboratory score averaging across occupied periods.
3. A light-load morning lecture scores strictly higher than a heavy-load afternoon
   lecture (both directly via `predict_slot_quality` and via `score_slot` with a
   partial timetable).
4. `scheduler.generate_timetable` preserves exact baseline behavior when
   `slot_scorer=None`, ranks highest-scoring candidates first when `slot_scorer`
   is provided, and preserves existing candidate order on ties.
5. A BBN-ranked timetable generated from `sample_data.json` passes independent
   hard-constraint verification (`constraints.validate_timetable()`).
6. Toggling the BBN setting in `app.TimetableSessionStateManager` marks any
   previously generated timetable as outdated, and `run_scheduling_pipeline` passes
   `slot_scorer` to the scheduler only when `use_bbn=True`.
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Any, Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import (
    TimetableSessionStateManager,
    build_bbn_cpt_dataframes,
    build_bbn_structure_dataframe,
)
from bbn import (
    COMFORT_STATES,
    FACULTY_COMFORT_CPT,
    LOAD_STATES,
    SESSION_TYPE_STATES,
    SLOT_QUALITY_CPT,
    SLOT_QUALITY_STATES,
    STUDENT_COMFORT_CPT,
    TIME_OF_DAY_STATES,
    classify_load,
    classify_session_type,
    classify_time_of_day,
    evaluate_timetable_sessions,
    infer_slot_quality_distribution,
    predict_slot_quality,
    score_slot,
)
from constraints import validate_timetable
from data import load_sample_data, validate_and_prepare_data
from scheduler import STATUS_SUCCESS, generate_timetable
from timetable_utils import build_master_schedule_dataframe, run_scheduling_pipeline


class TestBayesianBeliefNetwork(unittest.TestCase):
    """Test suite verifying BBN probability tables, inference, and CSP integration."""

    def test_01_all_cpt_and_posterior_probabilities_are_valid(self) -> None:
        """
        Every CPT entry and every marginalized posterior distribution over
        SlotQuality must have probabilities in [0, 1] that sum to 1.0.
        """
        # 1. StudentComfort CPT: complete 3 x 2 x 3 = 18 parent combinations
        self.assertEqual(len(STUDENT_COMFORT_CPT), 18)
        for tod in TIME_OF_DAY_STATES:
            for stype in SESSION_TYPE_STATES:
                for gload in LOAD_STATES:
                    key = (tod, stype, gload)
                    self.assertIn(key, STUDENT_COMFORT_CPT)
                    dist = STUDENT_COMFORT_CPT[key]
                    self.assertEqual(set(dist.keys()), set(COMFORT_STATES))
                    for prob in dist.values():
                        self.assertGreaterEqual(prob, 0.0)
                        self.assertLessEqual(prob, 1.0)
                    self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)

        # 2. FacultyComfort CPT: complete 3 parent states
        self.assertEqual(len(FACULTY_COMFORT_CPT), 3)
        for fload in LOAD_STATES:
            self.assertIn(fload, FACULTY_COMFORT_CPT)
            dist = FACULTY_COMFORT_CPT[fload]
            self.assertEqual(set(dist.keys()), set(COMFORT_STATES))
            for prob in dist.values():
                self.assertGreaterEqual(prob, 0.0)
                self.assertLessEqual(prob, 1.0)
            self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)

        # 3. SlotQuality CPT: complete 2 x 2 = 4 parent combinations
        self.assertEqual(len(SLOT_QUALITY_CPT), 4)
        for sc in COMFORT_STATES:
            for fc in COMFORT_STATES:
                key = (sc, fc)
                self.assertIn(key, SLOT_QUALITY_CPT)
                dist = SLOT_QUALITY_CPT[key]
                self.assertEqual(set(dist.keys()), set(SLOT_QUALITY_STATES))
                for prob in dist.values():
                    self.assertGreaterEqual(prob, 0.0)
                    self.assertLessEqual(prob, 1.0)
                self.assertAlmostEqual(sum(dist.values()), 1.0, places=6)

        # 4. Exact inference across all 54 evidence combinations
        for tod in TIME_OF_DAY_STATES:
            for stype in SESSION_TYPE_STATES:
                for gload in LOAD_STATES:
                    for fload in LOAD_STATES:
                        posterior = infer_slot_quality_distribution(tod, stype, gload, fload)
                        self.assertGreaterEqual(posterior["good"], 0.0)
                        self.assertLessEqual(posterior["good"], 1.0)
                        self.assertGreaterEqual(posterior["poor"], 0.0)
                        self.assertLessEqual(posterior["poor"], 1.0)
                        self.assertAlmostEqual(
                            posterior["good"] + posterior["poor"], 1.0, places=5
                        )

    def test_02_light_morning_lecture_scores_higher_than_heavy_afternoon_lecture(self) -> None:
        """
        A light-load morning lecture must score strictly higher than a heavy-load
        afternoon lecture both via direct inference and via `score_slot()` on a
        partial timetable.
        """
        morning_light_score = predict_slot_quality(
            time_of_day="morning",
            session_type="lecture",
            group_load="light",
            faculty_load="light",
        )
        afternoon_heavy_score = predict_slot_quality(
            time_of_day="afternoon",
            session_type="lecture",
            group_load="heavy",
            faculty_load="heavy",
        )
        self.assertGreater(morning_light_score, afternoon_heavy_score)

        # Also test via `score_slot` with realistic task, slots, and partial timetable
        lecture_task = {
            "task_id": "DSA_LEC_NEW",
            "subject_id": "DSA",
            "faculty_id": "FAC_01",
            "student_group": "CSE_3A",
            "duration": 1,
            "room_type": "classroom",
        }
        morning_slot = {"slot_id": "MON_1", "day": "Monday", "period": 1}
        afternoon_slot = {"slot_id": "MON_4", "day": "Monday", "period": 4}
        room = {"room_id": "ROOM_101", "room_type": "classroom"}

        # Empty partial timetable on Monday -> light group load (0) & light faculty load (0)
        score_morning_light = score_slot(lecture_task, morning_slot, room, [])

        # Partial timetable where CSE_3A and FAC_01 already have 3 periods on Monday -> heavy load (3)
        heavy_partial_timetable = [
            {
                "task_id": f"EXISTING_{p}",
                "faculty_id": "FAC_01",
                "student_group": "CSE_3A",
                "day": "Monday",
                "slot_id": f"MON_{p}",
                "slot_ids": [f"MON_{p}"],
                "periods": [p],
                "duration": 1,
            }
            for p in (1, 2, 3)
        ]
        score_afternoon_heavy = score_slot(
            lecture_task, afternoon_slot, room, heavy_partial_timetable
        )

        self.assertAlmostEqual(score_morning_light, morning_light_score, places=6)
        self.assertAlmostEqual(score_afternoon_heavy, afternoon_heavy_score, places=6)
        self.assertGreater(score_morning_light, score_afternoon_heavy)

    def test_03_evidence_buckets_and_multiperiod_lab_averaging(self) -> None:
        """
        Verifies TimeOfDay and Load bucketing rules and checks that multi-period
        labs average P(SlotQuality=good | evidence) across all occupied periods.
        """
        self.assertEqual(classify_time_of_day(1), "morning")
        self.assertEqual(classify_time_of_day(2), "morning")
        self.assertEqual(classify_time_of_day(3), "midday")
        self.assertEqual(classify_time_of_day(4), "afternoon")
        self.assertEqual(classify_time_of_day(6), "afternoon")

        self.assertEqual(classify_load(0), "light")
        self.assertEqual(classify_load(1), "light")
        self.assertEqual(classify_load(2), "medium")
        self.assertEqual(classify_load(3), "heavy")
        self.assertEqual(classify_load(5), "heavy")

        self.assertEqual(classify_session_type("lecture"), "lecture")
        self.assertEqual(classify_session_type("lab"), "lab")

        # 2-period lab occupying periods 2 (morning) and 3 (midday) with 1 existing group period
        lab_slots = [
            {"slot_id": "MON_2", "day": "Monday", "period": 2},
            {"slot_id": "MON_3", "day": "Monday", "period": 3},
        ]
        lab_task = {
            "task_id": "DSA_LAB_1",
            "subject_id": "DSA_LAB",
            "faculty_id": "FAC_01",
            "student_group": "CSE_3A",
            "duration": 2,
            "room_type": "lab",
            "consecutive_slots": lab_slots,
        }
        prior_timetable = [
            {
                "task_id": "DBMS_1",
                "faculty_id": "FAC_02",
                "student_group": "CSE_3A",  # Group has 1 period -> light; FAC_01 has 0 -> light
                "day": "Monday",
                "periods": [1],
                "duration": 1,
            }
        ]
        p2_expected = predict_slot_quality("morning", "lab", "light", "light")
        p3_expected = predict_slot_quality("midday", "lab", "light", "light")
        expected_avg = round((p2_expected + p3_expected) / 2.0, 6)

        actual_lab_score = score_slot(lab_task, lab_slots[0], None, prior_timetable)
        self.assertAlmostEqual(actual_lab_score, expected_avg, places=6)

    def test_04_scheduler_slot_scorer_ordering_ties_and_default_unchanged(self) -> None:
        """
        Verifies:
        - `slot_scorer=None` produces the exact same assignments as omitting `slot_scorer`.
        - Custom `slot_scorer` tries highest-scoring slot first.
        - Equal scores preserve the existing deterministic candidate order on ties.
        """
        slots = [
            {"slot_id": "MON_1", "day": "Monday", "period": 1},
            {"slot_id": "MON_2", "day": "Monday", "period": 2},
            {"slot_id": "MON_4", "day": "Monday", "period": 4},
        ]
        rooms = [
            {"room_id": "R1", "room_type": "classroom", "capacity": 60},
            {"room_id": "R2", "room_type": "classroom", "capacity": 60},
        ]
        tasks = [
            {
                "task_id": "T1",
                "subject_id": "SUB1",
                "subject_name": "Subject 1",
                "faculty_id": "FAC1",
                "student_group": "GRP1",
                "duration": 1,
                "room_type": "classroom",
            }
        ]

        res_default = generate_timetable(tasks, slots, rooms)
        res_none = generate_timetable(tasks, slots, rooms, slot_scorer=None)
        self.assertEqual(
            [(a.task_id, a.slot_id, a.room_id) for a in res_default.timetable],
            [(a.task_id, a.slot_id, a.room_id) for a in res_none.timetable],
        )

        # Tie-breaking check: constant scorer must keep exact existing order
        res_tie = generate_timetable(
            tasks, slots, rooms, slot_scorer=lambda t, s, r, tt: 0.5
        )
        self.assertEqual(
            [(a.task_id, a.slot_id, a.room_id) for a in res_default.timetable],
            [(a.task_id, a.slot_id, a.room_id) for a in res_tie.timetable],
        )

        # BBN scorer prefers morning (MON_1) over afternoon (MON_4) when only MON_4 vs MON_1 exist
        afternoon_first_slots = [
            {"slot_id": "MON_4", "day": "Monday", "period": 4},
            {"slot_id": "MON_1", "day": "Monday", "period": 1},
        ]
        res_no_bbn = generate_timetable(tasks, afternoon_first_slots, rooms[:1])
        res_with_bbn = generate_timetable(
            tasks, afternoon_first_slots, rooms[:1], slot_scorer=score_slot
        )
        self.assertEqual(res_no_bbn.timetable[0].slot_id, "MON_4")
        self.assertEqual(res_with_bbn.timetable[0].slot_id, "MON_1")

    def test_05_bbn_ranked_timetable_passes_validate_timetable(self) -> None:
        """
        Generates a complete timetable on `sample_data.json` with BBN slot ranking
        enabled (`use_bbn=True`) and verifies it passes `validate_timetable()` with
        zero hard-constraint violations.
        """
        raw_data = load_sample_data()
        prepared = validate_and_prepare_data(raw_data, raise_on_error=True)

        outcome = run_scheduling_pipeline(raw_data, use_bbn=True)
        self.assertTrue(outcome.is_valid_and_successful, outcome.user_message)
        self.assertTrue(outcome.use_bbn)
        self.assertIsNotNone(outcome.schedule_result)
        self.assertEqual(outcome.schedule_result.status, STATUS_SUCCESS)

        report = validate_timetable(
            outcome.schedule_result.timetable,
            data=prepared,
            subjects=prepared["subjects"],
        )
        self.assertTrue(report.is_valid, f"Validation failed: {report.errors}")
        self.assertEqual(len(report.issues), 0)

        # Also verify BBN scores and master schedule dataframe enrichment
        details, avg_score = evaluate_timetable_sessions(
            outcome.schedule_result.timetable, prepared["slots"]
        )
        self.assertEqual(len(details), len(outcome.schedule_result.timetable))
        self.assertGreater(avg_score, 0.0)
        self.assertLessEqual(avg_score, 1.0)

        master_df = build_master_schedule_dataframe(
            outcome.schedule_result.timetable,
            prepared["slots"],
            include_bbn_scores=True,
        )
        self.assertIn("BBN_Score", master_df.columns)
        self.assertEqual(len(master_df), len(outcome.schedule_result.timetable))

    def test_06_pipeline_passes_slot_scorer_only_when_use_bbn_true_and_ui_outdated_flag(self) -> None:
        """
        Verifies:
        1. `run_scheduling_pipeline(..., use_bbn=False)` does NOT pass `slot_scorer`
           to `scheduler_fn`, while `use_bbn=True` DOES pass `slot_scorer`.
        2. Changing the BBN toggle in `TimetableSessionStateManager` marks an
           already generated timetable as outdated (`is_result_outdated() == True`),
           and UI helper DataFrames build cleanly.
        """
        captured_kwargs: List[Dict[str, Any]] = []

        def spy_scheduler(*args: Any, **kwargs: Any) -> Any:
            captured_kwargs.append(dict(kwargs))
            return generate_timetable(*args, **kwargs)

        raw_data = load_sample_data()
        run_scheduling_pipeline(raw_data, use_bbn=False, scheduler_fn=spy_scheduler)
        self.assertNotIn("slot_scorer", captured_kwargs[-1])

        run_scheduling_pipeline(raw_data, use_bbn=True, scheduler_fn=spy_scheduler)
        self.assertIn("slot_scorer", captured_kwargs[-1])
        self.assertIs(captured_kwargs[-1]["slot_scorer"], score_slot)

        # Session state manager outdated check when toggling BBN checkbox
        state: Dict[str, Any] = {}
        manager = TimetableSessionStateManager(state)
        self.assertFalse(manager.use_bbn)

        outcome_1 = manager.generate_or_regenerate_timetable()
        self.assertTrue(outcome_1.is_valid_and_successful)
        self.assertFalse(manager.is_result_outdated())

        # Toggle BBN checkbox ON -> old timetable must be marked outdated
        manager.set_use_bbn(True)
        self.assertTrue(manager.is_result_outdated())

        # Regenerate -> fresh BBN-ranked timetable is no longer outdated
        outcome_2 = manager.generate_or_regenerate_timetable()
        self.assertTrue(outcome_2.is_valid_and_successful)
        self.assertTrue(outcome_2.use_bbn)
        self.assertFalse(manager.is_result_outdated())

        # Toggle BBN checkbox OFF -> marked outdated again
        manager.set_use_bbn(False)
        self.assertTrue(manager.is_result_outdated())

        # Check UI table builders
        struct_df = build_bbn_structure_dataframe()
        self.assertEqual(len(struct_df), 7)
        cpts = build_bbn_cpt_dataframes()
        self.assertEqual(len(cpts["StudentComfort"]), 18)
        self.assertEqual(len(cpts["FacultyComfort"]), 3)
        self.assertEqual(len(cpts["SlotQuality"]), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
