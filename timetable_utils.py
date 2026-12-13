"""
timetable_utils.py — Shared Display, Grid Formatting, CSV Export & Pipeline Helpers
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Used by Student 3's `app.py` to:
1. Compute dynamic dashboard summary metrics from the active scheduling configuration.
2. Fingerprint configuration state to detect when edits make a previously generated
   timetable outdated (`compute_config_signature`).
3. Orchestrate the end-to-end scheduling and double-validation pipeline
   (`run_scheduling_pipeline`):
   - Pre-scheduling input validation via Student 2's `validate_and_prepare_data()`
     and `validate_input_data()`.
   - Backtracking timetable generation via Student 1's `generate_timetable()`.
   - Post-scheduling independent audit via Student 2's `validate_timetable()`.
4. Construct readable weekly grid DataFrames (`build_weekly_grid_dataframe`) per
   student group, faculty member, or classroom/laboratory, accurately spanning
   multi-period laboratory sessions across all occupied periods.
5. Export validated timetables to CSV (`export_timetable_to_csv`).
"""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from bbn import (
    BBN_MODE_CSP_ONLY,
    BBN_MODE_HEURISTIC,
    BBN_MODE_TRAINED,
    DEFAULT_TRAINED_MODEL_PATH,
    BBNModel,
    TrainedBBNLoadError,
    evaluate_timetable_sessions,
    get_heuristic_bbn,
    get_trained_bbn_status,
    load_trained_bbn,
    make_slot_scorer,
    score_slot,
)
from constraints import (
    ValidationReport,
    is_valid_assignment,
    validate_input_data,
    validate_timetable,
)
from data import (
    DEFAULT_SAMPLE_DATA_PATH,
    load_data_from_json,
    load_sample_data,
    validate_and_prepare_data,
)
from scheduler import (
    STATUS_EMPTY_TASKS,
    STATUS_INVALID_INPUT,
    STATUS_SEARCH_LIMIT_REACHED,
    STATUS_SUCCESS,
    STATUS_UNSATISFIABLE,
    ScheduleResult,
    generate_timetable,
)

CANONICAL_DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

FREE_CELL_LABEL = "— Free —"


# ============================================================================
# Pipeline Execution Container
# ============================================================================

@dataclass
class PipelineExecutionOutcome:
    """
    Encapsulates the complete result of triggering 'Generate / Regenerate Timetable'
    in Student 3's frontend.

    Attributes:
        is_valid_and_successful: True ONLY if input validation passed, the scheduler
                                 succeeded, AND independent `validate_timetable()`
                                 confirmed 0 hard-constraint issues.
        stage_failed: None on success, or one of:
                      - "INPUT_VALIDATION"
                      - "SCHEDULER_SEARCH_LIMIT"
                      - "SCHEDULER_UNSATISFIABLE"
                      - "SCHEDULER_INVALID_INPUT"
                      - "POST_VALIDATION"
                      - "EXCEPTION"
        status_code: Machine-readable status string.
        user_message: Clear, human-readable status message for UI display.
        suggestions: Actionable troubleshooting tips when generation fails.
        input_report: `ValidationReport` from pre-scheduling `validate_input_data()`.
        schedule_result: `ScheduleResult` returned by Student 1's `generate_timetable()`,
                         or None if blocked at input validation.
        timetable_audit_report: `ValidationReport` from Student 2's `validate_timetable()`,
                                or None if scheduler did not produce a timetable.
        prepared_data: Normalized data dict from `validate_and_prepare_data()`.
        config_signature: SHA-256 fingerprint of the input data used for this run.
    """
    is_valid_and_successful: bool
    stage_failed: Optional[str]
    status_code: str
    user_message: str
    suggestions: List[str] = field(default_factory=list)
    input_report: Optional[ValidationReport] = None
    schedule_result: Optional[ScheduleResult] = None
    timetable_audit_report: Optional[ValidationReport] = None
    prepared_data: Optional[Dict[str, Any]] = None
    config_signature: str = ""
    use_bbn: bool = False
    bbn_mode: str = BBN_MODE_CSP_ONLY
    bbn_model_source: str = BBN_MODE_CSP_ONLY
    bbn_warning: Optional[str] = None


# ============================================================================
# Configuration Fingerprinting & Dashboard Summary Metrics
# ============================================================================

def compute_config_signature(
    raw_data: Dict[str, Any],
    use_bbn: bool = False,
    bbn_mode: Optional[str] = None,
) -> str:
    """
    Computes a deterministic SHA-256 hash of the current configuration dictionary
    and BBN scheduling mode so `app.py` can detect when user edits or changing
    the BBN toggle/mode make the last generated timetable outdated.
    """
    if not isinstance(raw_data, dict):
        return ""
    if bbn_mode is not None:
        effective_mode = str(bbn_mode).strip().lower()
    else:
        effective_mode = BBN_MODE_TRAINED if use_bbn else BBN_MODE_CSP_ONLY

    if effective_mode == BBN_MODE_CSP_ONLY:
        payload: Any = raw_data
    else:
        payload = {"raw_data": raw_data, "use_bbn": True, "bbn_mode": effective_mode}
    try:
        serialized = json.dumps(payload, sort_keys=True, default=str)
    except TypeError:
        serialized = str(payload)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def compute_dashboard_metrics(raw_data: Dict[str, Any]) -> Dict[str, int]:
    """
    Calculates live summary metrics from the actual input configuration (never hardcoded):
    - `total_subjects`: Number of subject definitions
    - `total_faculty`: Number of faculty members
    - `total_rooms`: Total rooms (classrooms + laboratories)
    - `classrooms_count`: Number of standard classrooms
    - `labs_count`: Number of laboratory rooms
    - `total_groups`: Number of student groups / sections
    - `total_weekly_sessions`: Sum of `weekly_sessions` across all subjects
    - `lab_sessions_count`: Sum of `weekly_sessions` for laboratory subjects
    - `lecture_sessions_count`: Sum of `weekly_sessions` for classroom lecture subjects
    - `total_required_periods`: Sum of `weekly_sessions * duration` across all subjects
    - `total_slots`: Number of configured time slots
    - `working_days_count`: Number of distinct working days in `slots`
    """
    if not isinstance(raw_data, dict):
        return {
            "total_subjects": 0,
            "lab_courses_count": 0,
            "lecture_courses_count": 0,
            "total_faculty": 0,
            "total_rooms": 0,
            "classrooms_count": 0,
            "labs_count": 0,
            "total_groups": 0,
            "total_weekly_sessions": 0,
            "lab_sessions_count": 0,
            "lecture_sessions_count": 0,
            "total_required_periods": 0,
            "total_slots": 0,
            "working_days_count": 0,
        }

    subjects = raw_data.get("subjects") or []
    faculty = raw_data.get("faculty") or []
    rooms = raw_data.get("rooms") or []
    slots = raw_data.get("slots") or []
    groups = raw_data.get("groups") or []

    classrooms_count = 0
    labs_count = 0
    for r in rooms:
        if isinstance(r, dict):
            rtype = str(r.get("type") or r.get("room_type") or "classroom").strip().lower()
            if rtype in ("lab", "laboratory", "computer_lab", "science_lab"):
                labs_count += 1
            else:
                classrooms_count += 1

    total_weekly_sessions = 0
    lab_sessions_count = 0
    lecture_sessions_count = 0
    lab_courses_count = 0
    lecture_courses_count = 0
    total_required_periods = 0
    inferred_groups = {
        str(g.get("id") or g.get("group_id") or "").strip()
        for g in groups
        if isinstance(g, dict) and (g.get("id") or g.get("group_id"))
    }

    for sub in subjects:
        if not isinstance(sub, dict):
            continue
        grp = str(sub.get("group_id") or sub.get("student_group") or "").strip()
        if grp:
            inferred_groups.add(grp)

        sessions = sub.get("weekly_sessions", sub.get("required_sessions", 1))
        duration = sub.get("duration", 1)
        if not isinstance(sessions, int) or isinstance(sessions, bool) or sessions < 0:
            sessions = 0
        if not isinstance(duration, int) or isinstance(duration, bool) or duration < 1:
            duration = 1

        total_weekly_sessions += sessions
        total_required_periods += sessions * duration

        rtype = str(sub.get("room_type") or sub.get("required_room_type") or "classroom").strip().lower()
        if rtype in ("lab", "laboratory") or duration > 1:
            lab_sessions_count += sessions
            lab_courses_count += 1
        else:
            lecture_sessions_count += sessions
            lecture_courses_count += 1

    distinct_days = {
        str(s.get("day") or "").strip()
        for s in slots
        if isinstance(s, dict) and s.get("day")
    }

    return {
        "total_subjects": len(subjects),
        "lab_courses_count": lab_courses_count,
        "lecture_courses_count": lecture_courses_count,
        "total_faculty": len(faculty),
        "total_rooms": len(rooms),
        "classrooms_count": classrooms_count,
        "labs_count": labs_count,
        "total_groups": len(inferred_groups),
        "total_weekly_sessions": total_weekly_sessions,
        "lab_sessions_count": lab_sessions_count,
        "lecture_sessions_count": lecture_sessions_count,
        "total_required_periods": total_required_periods,
        "total_slots": len(slots),
        "working_days_count": len(distinct_days),
    }


def compute_workload_breakdowns(raw_data: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """
    Computes live weekly session and required-period totals per faculty member
    and per student group from `raw_data`. Always includes configured faculty
    and student groups even when their active subject count drops to 0.
    """
    faculty_loads: Dict[str, Dict[str, int]] = {}
    group_loads: Dict[str, Dict[str, int]] = {}

    if not isinstance(raw_data, dict):
        return {"faculty": faculty_loads, "groups": group_loads}

    for f in raw_data.get("faculty") or []:
        if isinstance(f, dict):
            fid = str(f.get("id") or f.get("faculty_id") or "").strip()
            if fid:
                faculty_loads[fid] = {"subjects": 0, "sessions": 0, "periods": 0}

    for g in raw_data.get("groups") or []:
        if isinstance(g, dict):
            gid = str(g.get("id") or g.get("group_id") or "").strip()
            if gid:
                group_loads[gid] = {"subjects": 0, "sessions": 0, "periods": 0}

    for sub in raw_data.get("subjects") or []:
        if not isinstance(sub, dict):
            continue
        fid = str(sub.get("faculty_id") or sub.get("faculty") or "").strip()
        gid = str(sub.get("group_id") or sub.get("student_group") or "").strip()
        sessions = sub.get("weekly_sessions", sub.get("required_sessions", 1))
        duration = sub.get("duration", 1)
        if not isinstance(sessions, int) or isinstance(sessions, bool) or sessions < 0:
            sessions = 0
        if not isinstance(duration, int) or isinstance(duration, bool) or duration < 1:
            duration = 1
        periods = sessions * duration

        if fid:
            bucket = faculty_loads.setdefault(fid, {"subjects": 0, "sessions": 0, "periods": 0})
            bucket["subjects"] += 1
            bucket["sessions"] += sessions
            bucket["periods"] += periods
        if gid:
            bucket = group_loads.setdefault(gid, {"subjects": 0, "sessions": 0, "periods": 0})
            bucket["subjects"] += 1
            bucket["sessions"] += sessions
            bucket["periods"] += periods

    return {"faculty": faculty_loads, "groups": group_loads}


def delete_subject_from_dataset(
    raw_data: Dict[str, Any],
    subject_id: str,
    group_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Safely deletes a single subject or laboratory course from a deep copy of
    `raw_data` without mutating the caller's dictionary or removing shared
    entities (faculty, student groups, classrooms, laboratories, slots, or
    equipment).

    Matching policy:
      - Identifies the target subject by its stable `subject_id` (`id` / `subject_id`).
      - When `group_id` is supplied (recommended when multiple student sections
        share the same course code, e.g., `AIML` for `CSE_5A` and `CSE_5B`),
        removes ONLY the exact `(subject_id, group_id)` entry.
      - Also removes any optional subject-specific entries in `raw_data['tasks']`
        if that raw key exists.
      - Handles missing/nonexistent IDs gracefully without raising an exception.
    """
    target_id = str(subject_id or "").strip()
    target_grp = str(group_id).strip() if group_id is not None and str(group_id).strip() else None

    if not isinstance(raw_data, dict):
        return {
            "deleted": False,
            "subject": None,
            "removed_index": None,
            "updated_data": raw_data,
            "remaining_subjects": 0,
            "validation_report": validate_input_data(raw_data),
            "message": "Active scheduling dataset is invalid.",
        }

    updated = copy.deepcopy(raw_data)
    subjects = list(updated.get("subjects") or [])

    if not target_id:
        return {
            "deleted": False,
            "subject": None,
            "removed_index": None,
            "updated_data": updated,
            "remaining_subjects": len(subjects),
            "validation_report": validate_input_data(updated),
            "message": "Subject ID cannot be empty.",
        }

    remove_idx: Optional[int] = None
    for idx, sub in enumerate(subjects):
        if not isinstance(sub, dict):
            continue
        existing_id = str(sub.get("id") or sub.get("subject_id") or "").strip()
        existing_grp = str(sub.get("group_id") or sub.get("student_group") or "").strip()
        if existing_id != target_id:
            continue
        if target_grp is not None and existing_grp != target_grp:
            continue
        remove_idx = idx
        break

    if remove_idx is None:
        qualifier = f" for group '{target_grp}'" if target_grp else ""
        return {
            "deleted": False,
            "subject": None,
            "removed_index": None,
            "updated_data": updated,
            "remaining_subjects": len(subjects),
            "validation_report": validate_input_data(updated),
            "message": f"Subject '{target_id}'{qualifier} is no longer available in the active dataset.",
        }

    removed_subject = subjects.pop(remove_idx)
    updated["subjects"] = subjects

    # Clean up optional raw subject-specific task entries if present
    if isinstance(updated.get("tasks"), list):
        removed_grp = str(removed_subject.get("group_id") or removed_subject.get("student_group") or "").strip()
        updated["tasks"] = [
            t for t in updated["tasks"]
            if not (
                isinstance(t, dict)
                and str(t.get("subject_id") or "").strip() == target_id
                and (
                    not removed_grp
                    or str(t.get("group_id") or t.get("student_group") or "").strip() == removed_grp
                )
            )
        ]

    sub_name = str(removed_subject.get("name") or target_id).strip()
    report = validate_input_data(updated)
    return {
        "deleted": True,
        "subject": removed_subject,
        "removed_index": remove_idx,
        "updated_data": updated,
        "remaining_subjects": len(subjects),
        "validation_report": report,
        "message": f"{sub_name} ({target_id}) deleted successfully.",
    }


def restore_subject_to_dataset(
    raw_data: Dict[str, Any],
    subject_entry: Dict[str, Any],
    index: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Restores a previously deleted subject entry into a deep copy of `raw_data`
    at its original index (if provided), preventing duplicate `(subject_id, group_id)`
    entries.
    """
    if not isinstance(raw_data, dict) or not isinstance(subject_entry, dict):
        return {
            "restored": False,
            "updated_data": raw_data,
            "message": "No valid subject record available to restore.",
        }

    updated = copy.deepcopy(raw_data)
    subjects = list(updated.get("subjects") or [])
    sub_copy = copy.deepcopy(subject_entry)
    sub_id = str(sub_copy.get("id") or sub_copy.get("subject_id") or "").strip()
    sub_grp = str(sub_copy.get("group_id") or sub_copy.get("student_group") or "").strip()
    sub_name = str(sub_copy.get("name") or sub_id).strip()

    if not sub_id:
        return {
            "restored": False,
            "updated_data": updated,
            "message": "Cannot restore subject without a valid Subject ID.",
        }

    for existing in subjects:
        if not isinstance(existing, dict):
            continue
        ex_id = str(existing.get("id") or existing.get("subject_id") or "").strip()
        ex_grp = str(existing.get("group_id") or existing.get("student_group") or "").strip()
        if ex_id == sub_id and ex_grp == sub_grp:
            return {
                "restored": False,
                "updated_data": updated,
                "message": f"Subject '{sub_name} ({sub_id})' for group '{sub_grp}' already exists in the active dataset.",
            }

    if isinstance(index, int):
        insert_pos = max(0, min(index, len(subjects)))
        subjects.insert(insert_pos, sub_copy)
    else:
        subjects.append(sub_copy)

    updated["subjects"] = subjects
    return {
        "restored": True,
        "subject": sub_copy,
        "updated_data": updated,
        "validation_report": validate_input_data(updated),
        "message": f"{sub_name} ({sub_id}) restored successfully.",
    }


# ============================================================================
# End-to-End Scheduling & Validation Pipeline
# ============================================================================

def run_scheduling_pipeline(
    raw_data: Dict[str, Any],
    max_nodes: Optional[int] = 50_000,
    enable_forward_checking: bool = True,
    use_bbn: bool = False,
    bbn_mode: Optional[str] = None,
    model_path: Optional[Union[str, Path]] = None,
    scheduler_fn: Callable[..., ScheduleResult] = generate_timetable,
    assignment_validator_fn: Callable[..., bool] = is_valid_assignment,
    timetable_validator_fn: Callable[..., ValidationReport] = validate_timetable,
) -> PipelineExecutionOutcome:
    """
    Executes the complete integrated workflow connecting Student 2's `data.py` and
    `constraints.py` with Student 1's `scheduler.py` and the BBN module (`bbn.py`):

    Supports three explicit scheduling modes via `bbn_mode`:
      - `'csp_only'`  (or `bbn_mode=None, use_bbn=False`): CSP backtracking only.
      - `'heuristic'`: CSP + original manually defined heuristic BBN.
      - `'trained'`:   CSP + data-trained BBN loaded from `models/trained_bbn.json`
                       (fails cleanly with a clear warning if the trained artifact is
                       missing or invalid — never silently presents heuristic as trained).

    Legacy calls with `use_bbn=True, bbn_mode=None` pass `bbn.score_slot` directly
    (which prefers the loaded trained artifact when available) for backwards compatibility.
    """
    explicit_mode = str(bbn_mode).strip().lower() if bbn_mode is not None else None
    if explicit_mode is not None:
        if explicit_mode not in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
            raise ValueError(
                f"Invalid bbn_mode {bbn_mode!r}. Expected 'csp_only', 'heuristic', or 'trained'."
            )
        effective_use_bbn = explicit_mode != BBN_MODE_CSP_ONLY
        requested_mode = explicit_mode
    else:
        effective_use_bbn = bool(use_bbn)
        requested_mode = BBN_MODE_TRAINED if effective_use_bbn else BBN_MODE_CSP_ONLY

    sig = compute_config_signature(raw_data, use_bbn=effective_use_bbn, bbn_mode=requested_mode)

    try:
        prepared = validate_and_prepare_data(raw_data, raise_on_error=False)
    except Exception as exc:
        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="EXCEPTION",
            status_code="PIPELINE_ERROR",
            user_message=f"Unexpected error during data preparation: {exc}",
            suggestions=["Check that all input fields contain valid text or integer values."],
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=BBN_MODE_CSP_ONLY,
        )

    input_report: ValidationReport = prepared["validation_report"]

    # Stage 1: Pre-scheduling Input Validation Gate
    if not prepared["is_valid"]:
        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="INPUT_VALIDATION",
            status_code="INVALID_INPUT_DATA",
            user_message=(
                f"Input validation failed with {len(input_report.issues)} error(s). "
                "Please fix the highlighted configuration issues before generating a timetable."
            ),
            suggestions=[
                "Verify that every subject references an existing Faculty ID and Student Group ID.",
                "Ensure every time slot has a valid 'HH:MM' start and end time where end > start.",
                "Ensure at least one room of the required type ('classroom' or 'lab') has enough capacity for each subject.",
            ],
            input_report=input_report,
            schedule_result=None,
            timetable_audit_report=None,
            prepared_data=prepared,
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=BBN_MODE_CSP_ONLY,
        )

    # Resolve BBN slot scorer honestly according to requested mode
    active_model_source = BBN_MODE_CSP_ONLY
    bbn_warning: Optional[str] = None
    active_scorer: Optional[Callable[..., float]] = None
    target_model_path = Path(model_path) if model_path is not None else DEFAULT_TRAINED_MODEL_PATH

    if effective_use_bbn:
        if explicit_mode == BBN_MODE_HEURISTIC:
            active_scorer = make_slot_scorer(get_heuristic_bbn())
            active_model_source = BBN_MODE_HEURISTIC
        elif explicit_mode == BBN_MODE_TRAINED:
            try:
                trained_model = load_trained_bbn(model_path=target_model_path)
            except TrainedBBNLoadError as exc:
                return PipelineExecutionOutcome(
                    is_valid_and_successful=False,
                    stage_failed="BBN_MODEL_LOAD",
                    status_code="TRAINED_BBN_UNAVAILABLE",
                    user_message=f"Could not load the data-trained BBN model: {exc}",
                    suggestions=[
                        "Run `python scripts/generate_training_data.py` followed by `python train_bbn.py` to generate and train the BBN artifact.",
                        "Alternatively, explicitly select 'CSP + Original Heuristic BBN' or 'CSP Only' mode.",
                    ],
                    input_report=input_report,
                    schedule_result=None,
                    timetable_audit_report=None,
                    prepared_data=prepared,
                    config_signature=sig,
                    use_bbn=True,
                    bbn_mode=BBN_MODE_TRAINED,
                    bbn_model_source="unavailable",
                    bbn_warning=str(exc),
                )
            active_scorer = make_slot_scorer(trained_model)
            active_model_source = BBN_MODE_TRAINED
        else:
            # Legacy `use_bbn=True` with `bbn_mode=None`: pass `score_slot` directly
            trained_ok, _, warn_msg = get_trained_bbn_status(model_path=target_model_path)
            active_scorer = score_slot
            if trained_ok:
                active_model_source = BBN_MODE_TRAINED
            else:
                active_model_source = BBN_MODE_HEURISTIC
                bbn_warning = (
                    f"Trained BBN artifact unavailable ({warn_msg}); legacy `use_bbn=True` "
                    "fell back to original heuristic CPTs (not labeled as trained)."
                )

    # Create a closure that binds `prepared` as `data` into `assignment_validator_fn`
    def _bound_validator(task: Any, slot: Any, room: Any, timetable: Sequence[Any]) -> bool:
        try:
            return assignment_validator_fn(task, slot, room, timetable, prepared)
        except TypeError:
            return assignment_validator_fn(task, slot, room, timetable)

    # Stage 2: Invoke Student 1's Backtracking Scheduler
    # Pass `slot_scorer` ONLY when BBN is enabled.
    scheduler_kwargs: Dict[str, Any] = {
        "tasks": prepared["tasks"],
        "slots": prepared["slots"],
        "rooms": prepared["rooms"],
        "validator": _bound_validator,
        "max_nodes": max_nodes,
        "enable_forward_checking": enable_forward_checking,
    }
    if active_scorer is not None:
        scheduler_kwargs["slot_scorer"] = active_scorer

    try:
        schedule_result = scheduler_fn(**scheduler_kwargs)
    except Exception as exc:
        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="EXCEPTION",
            status_code="SCHEDULER_EXCEPTION",
            user_message=f"Unexpected error while running the scheduling engine: {exc}",
            suggestions=["Review the input configuration or reload the sample dataset."],
            input_report=input_report,
            prepared_data=prepared,
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=active_model_source,
            bbn_warning=bbn_warning,
        )

    # Stage 3: Interpret Scheduler Failures (Distinguishing Search Limit vs. Unsatisfiable)
    if not schedule_result.success:
        if schedule_result.status == STATUS_SEARCH_LIMIT_REACHED or schedule_result.statistics.search_limit_reached:
            return PipelineExecutionOutcome(
                is_valid_and_successful=False,
                stage_failed="SCHEDULER_SEARCH_LIMIT",
                status_code=STATUS_SEARCH_LIMIT_REACHED,
                user_message=schedule_result.message,
                suggestions=[
                    "The search stopped at the configured node limit before proving whether a solution exists.",
                    "Increase the 'Max Search Nodes' limit in the sidebar and click 'Regenerate Timetable'.",
                    "Keep 'Forward Checking' enabled to prune dead-end branches earlier.",
                ],
                input_report=input_report,
                schedule_result=schedule_result,
                timetable_audit_report=None,
                prepared_data=prepared,
                config_signature=sig,
                use_bbn=effective_use_bbn,
                bbn_mode=requested_mode,
                bbn_model_source=active_model_source,
                bbn_warning=bbn_warning,
            )

        if schedule_result.status == STATUS_INVALID_INPUT:
            return PipelineExecutionOutcome(
                is_valid_and_successful=False,
                stage_failed="SCHEDULER_INVALID_INPUT",
                status_code=STATUS_INVALID_INPUT,
                user_message=schedule_result.message,
                suggestions=["Check that time slots, rooms, and subjects are properly configured."],
                input_report=input_report,
                schedule_result=schedule_result,
                timetable_audit_report=None,
                prepared_data=prepared,
                config_signature=sig,
                use_bbn=effective_use_bbn,
                bbn_mode=requested_mode,
                bbn_model_source=active_model_source,
                bbn_warning=bbn_warning,
            )

        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="SCHEDULER_UNSATISFIABLE",
            status_code=STATUS_UNSATISFIABLE,
            user_message=schedule_result.message,
            suggestions=[
                "Expand faculty available time slots for heavily loaded instructors.",
                "Add more available time slots or reduce the number of weekly sessions per subject.",
                "Verify that laboratory subjects have at least two consecutive available periods on the same day.",
                "Check if multiple large classes are competing for a single high-capacity room.",
            ],
            input_report=input_report,
            schedule_result=schedule_result,
            timetable_audit_report=None,
            prepared_data=prepared,
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=active_model_source,
            bbn_warning=bbn_warning,
        )

    # Stage 4: Independent Post-Scheduling Verification via `validate_timetable()`
    try:
        audit_report = timetable_validator_fn(
            schedule_result.timetable,
            data=prepared,
            subjects=prepared["subjects"],
        )
    except Exception as exc:
        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="POST_VALIDATION",
            status_code="POST_VALIDATION_ERROR",
            user_message=f"Error while validating the generated timetable: {exc}",
            input_report=input_report,
            schedule_result=schedule_result,
            prepared_data=prepared,
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=active_model_source,
            bbn_warning=bbn_warning,
        )

    if not audit_report.is_valid:
        return PipelineExecutionOutcome(
            is_valid_and_successful=False,
            stage_failed="POST_VALIDATION",
            status_code="TIMETABLE_VALIDATION_FAILED",
            user_message=(
                f"The generated timetable was rejected by independent post-scheduling "
                f"validation ({len(audit_report.issues)} constraint violation(s) found)."
            ),
            suggestions=[
                "Inspect the reported constraint issues below; a valid timetable must have 0 hard-constraint conflicts."
            ],
            input_report=input_report,
            schedule_result=schedule_result,
            timetable_audit_report=audit_report,
            prepared_data=prepared,
            config_signature=sig,
            use_bbn=effective_use_bbn,
            bbn_mode=requested_mode,
            bbn_model_source=active_model_source,
            bbn_warning=bbn_warning,
        )

    return PipelineExecutionOutcome(
        is_valid_and_successful=True,
        stage_failed=None,
        status_code=schedule_result.status,
        user_message=schedule_result.message,
        suggestions=[],
        input_report=input_report,
        schedule_result=schedule_result,
        timetable_audit_report=audit_report,
        prepared_data=prepared,
        config_signature=sig,
        use_bbn=effective_use_bbn,
        bbn_mode=requested_mode,
        bbn_model_source=active_model_source,
        bbn_warning=bbn_warning,
    )


# ============================================================================
# Weekly Timetable Grid & Tabular Formatting
# ============================================================================

def _extract_field(obj: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(obj, dict) and k in obj and obj[k] is not None:
            return obj[k]
        if hasattr(obj, k) and getattr(obj, k) is not None:
            return getattr(obj, k)
    return default


def _sort_days(days: Sequence[str]) -> List[str]:
    unique_days = list(dict.fromkeys(days))
    day_rank = {d.lower(): idx for idx, d in enumerate(CANONICAL_DAY_ORDER)}
    return sorted(unique_days, key=lambda d: (day_rank.get(d.lower(), 99), d))


def build_weekly_grid_dataframe(
    timetable: Sequence[Any],
    slots: Sequence[Dict[str, Any]],
    filter_by: str = "group",
    filter_value: Optional[str] = None,
) -> pd.DataFrame:
    """
    Constructs a readable 2D weekly timetable grid `DataFrame` with:
    - Rows: Time periods in chronological order (e.g., `"Period 1 (09:00-10:00)"`)
    - Columns: Working days in canonical order (`Monday`, `Tuesday`, ...)
    - Cells: Formatted class details including Subject, Faculty, Room, Student Group,
             and explicit multi-period Laboratory indicators (`[LAB - Part 1/2]`,
             `[LAB - Part 2/2]`) across every occupied slot.
    - Empty slots: Marked clearly as `"— Free —"`.

    Args:
        timetable: Validated list of `ScheduledAssignment` objects or dicts.
        slots: Normalized list of time slot dicts from `prepared_data["slots"]`.
        filter_by: One of `"group"` (Student Group), `"faculty"` (Faculty ID),
                   or `"room"` (Room ID).
        filter_value: Specific ID to filter for (e.g., `"CSE_3A"`, `"FAC_01"`, `"ROOM_101"`).
    """
    if not slots:
        return pd.DataFrame()

    # Build ordered list of days and period rows
    days = _sort_days([str(s.get("day") or "").strip() for s in slots if s.get("day")])

    # Map (day, period) -> slot_id and period -> row label
    slot_by_id: Dict[str, Dict[str, Any]] = {}
    period_labels: Dict[int, str] = {}
    day_period_to_slot_id: Dict[Tuple[str, int], str] = {}

    for s in sorted(slots, key=lambda x: int(x.get("period", 1))):
        sid = str(s.get("id") or s.get("slot_id") or "").strip()
        day = str(s.get("day") or "").strip()
        period = int(s.get("period", 1))
        start = str(s.get("start") or "").strip()
        end = str(s.get("end") or "").strip()
        time_range = str(s.get("time_range") or (f"{start}-{end}" if start and end else "")).strip()

        slot_by_id[sid] = s
        day_period_to_slot_id[(day, period)] = sid
        if period not in period_labels:
            if time_range:
                period_labels[period] = f"Period {period} ({time_range})"
            else:
                period_labels[period] = f"Period {period}"

    ordered_periods = sorted(period_labels.keys())
    grid_data: Dict[str, List[str]] = {
        "Time Slot": [period_labels[p] for p in ordered_periods]
    }
    for d in days:
        grid_data[d] = [FREE_CELL_LABEL for _ in ordered_periods]

    period_to_row_idx = {p: idx for idx, p in enumerate(ordered_periods)}

    # Populate grid cells from scheduled assignments
    for entry in timetable:
        grp_id = str(_extract_field(entry, "student_group", "group_id", default="")).strip()
        fac_id = str(_extract_field(entry, "faculty_id", default="")).strip()
        fac_name = str(_extract_field(entry, "faculty_name", default=fac_id)).strip()
        room_id = str(_extract_field(entry, "room_id", default="")).strip()
        room_name = str(_extract_field(entry, "room_name", default=room_id)).strip()
        room_type = str(_extract_field(entry, "room_type", "required_room_type", default="classroom")).strip().lower()
        sub_id = str(_extract_field(entry, "subject_id", default="")).strip()
        sub_name = str(_extract_field(entry, "subject_name", default=sub_id)).strip()
        duration = int(_extract_field(entry, "duration", default=1))

        if filter_value:
            if filter_by == "group" and grp_id != filter_value:
                continue
            if filter_by == "faculty" and fac_id != filter_value:
                continue
            if filter_by == "room" and room_id != filter_value:
                continue

        spanned_slot_ids = _extract_field(entry, "slot_ids", default=None)
        if not spanned_slot_ids:
            single_sid = _extract_field(entry, "slot_id", default="")
            spanned_slot_ids = [single_sid] if single_sid else []

        is_lab = room_type in ("lab", "laboratory") or duration > 1
        total_span = len(spanned_slot_ids)

        for idx, sid in enumerate(spanned_slot_ids):
            slot_meta = slot_by_id.get(str(sid).strip())
            if not slot_meta:
                continue
            day = str(slot_meta.get("day") or "").strip()
            period = int(slot_meta.get("period", 1))
            if day not in grid_data or period not in period_to_row_idx:
                continue

            row_idx = period_to_row_idx[period]
            if is_lab and total_span > 1:
                badge = f"[LAB {idx + 1}/{total_span}] "
            elif is_lab:
                badge = "[LAB] "
            else:
                badge = ""

            if filter_by == "group":
                cell_text = f"{badge}{sub_name} ({sub_id}) | {fac_name} | {room_name}"
            elif filter_by == "faculty":
                cell_text = f"{badge}{sub_name} ({sub_id}) | Group: {grp_id} | {room_name}"
            elif filter_by == "room":
                cell_text = f"{badge}{sub_name} ({sub_id}) | Group: {grp_id} | {fac_name}"
            else:
                cell_text = f"{badge}[{grp_id}] {sub_name} ({sub_id}) | {fac_name} | {room_name}"

            current_val = grid_data[day][row_idx]
            if current_val == FREE_CELL_LABEL:
                grid_data[day][row_idx] = cell_text
            else:
                grid_data[day][row_idx] = f"{current_val} ; {cell_text}"

    return pd.DataFrame(grid_data)


def build_master_schedule_dataframe(
    timetable: Sequence[Any],
    slots: Sequence[Dict[str, Any]],
    include_bbn_scores: bool = False,
    bbn_model: Optional[BBNModel] = None,
) -> pd.DataFrame:
    """
    Converts a validated timetable into a flat, sorted Pandas DataFrame containing
    every scheduled session and its complete metadata (also used for CSV export).
    When `include_bbn_scores=True`, appends each session's BBN evidence states and
    `BBN_Score` (`P(SlotQuality=good | evidence)`) under `bbn_model` (or default).
    """
    slot_by_id: Dict[str, Dict[str, Any]] = {
        str(s.get("id") or s.get("slot_id") or "").strip(): s
        for s in (slots or [])
        if isinstance(s, dict)
    }
    day_rank = {d.lower(): idx for idx, d in enumerate(CANONICAL_DAY_ORDER)}
    bbn_by_task: Dict[str, Dict[str, Any]] = {}
    if include_bbn_scores:
        bbn_by_task, _ = evaluate_timetable_sessions(timetable, slots, model=bbn_model)

    rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(timetable):
        task_id = str(_extract_field(entry, "task_id", "id", default=f"SESSION_{idx + 1}")).strip()
        spanned_slot_ids = list(_extract_field(entry, "slot_ids", default=[]) or [])
        if not spanned_slot_ids:
            single_sid = str(_extract_field(entry, "slot_id", default="")).strip()
            if single_sid:
                spanned_slot_ids = [single_sid]

        first_slot = slot_by_id.get(spanned_slot_ids[0], {}) if spanned_slot_ids else {}
        last_slot = slot_by_id.get(spanned_slot_ids[-1], {}) if spanned_slot_ids else {}

        day = str(_extract_field(entry, "day", default=first_slot.get("day", ""))).strip()
        start_period = int(_extract_field(entry, "period", default=first_slot.get("period", 1)))
        periods = _extract_field(entry, "periods", default=[start_period])
        periods_str = ", ".join(str(p) for p in periods)

        start_time = str(first_slot.get("start") or "").strip()
        end_time = str(last_slot.get("end") or "").strip()
        if (not start_time or not end_time) and _extract_field(entry, "time_range", default=""):
            tr = str(_extract_field(entry, "time_range", default=""))
            if "-" in tr:
                parts = [p.strip() for p in tr.split("-", 1)]
                start_time = start_time or parts[0]
                end_time = end_time or parts[1]

        sub_id = str(_extract_field(entry, "subject_id", default="")).strip()
        sub_name = str(_extract_field(entry, "subject_name", default=sub_id)).strip()
        fac_id = str(_extract_field(entry, "faculty_id", default="")).strip()
        fac_name = str(_extract_field(entry, "faculty_name", default=fac_id)).strip()
        grp_id = str(_extract_field(entry, "student_group", "group_id", default="")).strip()
        room_id = str(_extract_field(entry, "room_id", default="")).strip()
        room_name = str(_extract_field(entry, "room_name", default=room_id)).strip()
        room_type = str(_extract_field(entry, "room_type", "required_room_type", default="classroom")).strip()
        duration = int(_extract_field(entry, "duration", default=len(spanned_slot_ids) or 1))
        session_num = int(_extract_field(entry, "session_number", default=1))
        total_sessions = int(_extract_field(entry, "total_sessions", default=1))

        row_record: Dict[str, Any] = {
            "_day_rank": day_rank.get(day.lower(), 99),
            "_period_rank": start_period,
            "Day": day,
            "Period": periods_str,
            "Slot_IDs": ", ".join(spanned_slot_ids),
            "Start_Time": start_time,
            "End_Time": end_time,
            "Subject_ID": sub_id,
            "Subject_Name": sub_name,
            "Faculty_ID": fac_id,
            "Faculty_Name": fac_name,
            "Student_Group": grp_id,
            "Room_ID": room_id,
            "Room_Name": room_name,
            "Room_Type": room_type,
            "Session_Duration": duration,
            "Session_Number": session_num,
            "Total_Weekly_Sessions": total_sessions,
        }
        if include_bbn_scores:
            bbn_info = bbn_by_task.get(task_id, {})
            row_record["Time_Of_Day"] = bbn_info.get("time_of_day", "")
            row_record["Session_Type"] = bbn_info.get("session_type", "")
            row_record["Group_Load"] = bbn_info.get("group_load", "")
            row_record["Faculty_Load"] = bbn_info.get("faculty_load", "")
            row_record["BBN_Score"] = bbn_info.get("bbn_score", 0.0)
        rows.append(row_record)

    rows.sort(key=lambda r: (r["_day_rank"], r["_period_rank"], r["Student_Group"], r["Subject_ID"]))
    for r in rows:
        r.pop("_day_rank", None)
        r.pop("_period_rank", None)

    columns = [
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
        "Session_Number",
        "Total_Weekly_Sessions",
    ]
    if include_bbn_scores:
        columns.extend(["Time_Of_Day", "Session_Type", "Group_Load", "Faculty_Load", "BBN_Score"])
    return pd.DataFrame(rows, columns=columns)


def export_timetable_to_csv(
    outcome: PipelineExecutionOutcome,
    output_file_path: Optional[Union[str, Path]] = None,
) -> str:
    """
    Exports a verified, conflict-free timetable from `outcome` into a CSV string
    (and optionally writes it to `output_file_path`, e.g., `outputs/generated_timetable.csv`).

    Refuses to export failed or invalid schedules: raises `ValueError` if
    `outcome.is_valid_and_successful` is False.
    """
    if outcome is None or not outcome.is_valid_and_successful or outcome.schedule_result is None:
        raise ValueError(
            "Cannot export timetable to CSV: no valid, conflict-free timetable is available."
        )

    slots = (outcome.prepared_data or {}).get("slots") or []
    df = build_master_schedule_dataframe(outcome.schedule_result.timetable, slots)

    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    csv_content = buf.getvalue()

    if output_file_path is not None:
        out_path = Path(output_file_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(csv_content, encoding="utf-8")

    return csv_content