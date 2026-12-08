"""
scheduler.py — Core Timetable Scheduling Engine (Student 1 Module)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Responsibilities implemented in this module:
1. Representation and normalization of scheduling inputs (subjects/tasks, slots, rooms).
2. Expansion of weekly subject requirements into individual session tasks.
3. Constraint Satisfaction Problem (CSP) solver using recursive backtracking.
4. Most Constrained Variable (MCV / Minimum Remaining Values) task selection heuristic.
5. Least Constraining Value (LCV) inspired deterministic candidate ordering.
6. Forward Checking to prune dead-end branches early.
7. Clean integration with Student 2's `constraints.py` via `is_valid_assignment`.
8. Comprehensive input validation, immutability guarantees, search-limit protection,
   and structured result/statistics reporting for Student 3's `app.py`.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union


# ============================================================================
# Status Constants
# ============================================================================

STATUS_SUCCESS = "SUCCESS"
STATUS_EMPTY_TASKS = "EMPTY_TASKS"
STATUS_INVALID_INPUT = "INVALID_INPUT"
STATUS_UNSATISFIABLE = "UNSATISFIABLE"
STATUS_SEARCH_LIMIT_REACHED = "SEARCH_LIMIT_REACHED"


# ============================================================================
# Data Structures
# ============================================================================

class _DictCompatibleMixin:
    """
    Mixin enabling dataclass instances to be accessed like standard Python dicts
    (`obj["field"]`, `obj.get("field")`, `"field" in obj`) as well as attributes
    (`obj.field`). This guarantees seamless interoperability with Student 2's
    `constraints.py` and Student 3's `app.py` regardless of whether they use
    dictionary syntax or attribute access.
    """

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(f"Key '{key}' not found in {self.__class__.__name__}")

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def keys(self) -> List[str]:
        return list(self.__dataclass_fields__.keys())  # type: ignore[attr-defined]

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for k in self.keys():
            val = getattr(self, k)
            if isinstance(val, _DictCompatibleMixin):
                result[k] = val.to_dict()
            elif isinstance(val, list):
                result[k] = [
                    item.to_dict() if isinstance(item, _DictCompatibleMixin) else copy.deepcopy(item)
                    for item in val
                ]
            elif isinstance(val, set):
                result[k] = sorted(list(val))
            else:
                result[k] = copy.deepcopy(val)
        return result


@dataclass
class TimeSlot(_DictCompatibleMixin):
    """
    Represents a single atomic period in the weekly college schedule.

    Attributes:
        slot_id: Unique identifier for the slot (e.g., "MON_P1").
        day: Working day name or code (e.g., "Monday" or "MON").
        period: 1-based integer period index within the day (used to verify
                consecutive slots for multi-period laboratory sessions).
        time_range: Optional human-readable label (e.g., "09:00-10:00").
    """
    slot_id: str
    day: str
    period: int
    time_range: str = ""


@dataclass
class Room(_DictCompatibleMixin):
    """
    Represents a classroom or laboratory available for scheduling.

    Attributes:
        room_id: Unique identifier for the room (e.g., "R101", "LAB201").
        name: Human-readable room name.
        room_type: Category of room, e.g., "classroom" or "lab".
        capacity: Maximum student seating capacity.
        resources: Set/list of available equipment tags (e.g., ["projector", "computers"]).
        available_slot_ids: Optional set of slot_ids when the room is open.
                            If None, the room is assumed available in all schedule slots.
    """
    room_id: str
    name: str = ""
    room_type: str = "classroom"
    capacity: int = 60
    resources: List[str] = field(default_factory=list)
    available_slot_ids: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.room_id


@dataclass
class SchedulingTask(_DictCompatibleMixin):
    """
    Represents an individual schedulable class or laboratory session.

    If a subject requires 4 lectures per week, `expand_subject_requirements()`
    generates 4 separate `SchedulingTask` objects (with `session_number` 1..4),
    each of which must be scheduled exactly once.

    Attributes:
        task_id: Unique identifier for this individual session task.
        subject_id: Identifier of the course/subject (e.g., "CS301").
        subject_name: Human-readable course name (e.g., "Data Structures").
        faculty_id: Identifier of the assigned instructor (e.g., "FAC_A").
        faculty_name: Human-readable faculty name.
        student_group: Identifier of the class/section (e.g., "CSE-3A").
        duration: Number of consecutive time slots required (1 for standard lecture,
                  >=2 for laboratory or extended workshop).
        room_type: Required room type ("classroom", "lab", etc.).
        required_capacity: Minimum seating capacity required.
        required_resources: Equipment/resources required by this session.
        faculty_available_slot_ids: Optional explicit list of slot_ids when the
                                    assigned faculty member is available.
        allowed_room_ids: Optional explicit whitelist of room_ids for this task.
        allowed_days: Optional explicit whitelist of days for this task.
        session_number: 1-based index of this session among the subject's weekly sessions.
        total_sessions: Total weekly sessions required for this subject.
        consecutive_slots: Populated dynamically when testing a multi-slot candidate
                           so `constraints.py` can inspect all spanned `TimeSlot`s.
    """
    task_id: str
    subject_id: str
    subject_name: str
    faculty_id: str
    student_group: str
    faculty_name: str = ""
    duration: int = 1
    room_type: str = "classroom"
    required_capacity: int = 0
    required_resources: List[str] = field(default_factory=list)
    faculty_available_slot_ids: Optional[List[str]] = None
    allowed_room_ids: Optional[List[str]] = None
    allowed_days: Optional[List[str]] = None
    session_number: int = 1
    total_sessions: int = 1
    consecutive_slots: List[TimeSlot] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.faculty_name:
            self.faculty_name = self.faculty_id


@dataclass
class ScheduledAssignment(_DictCompatibleMixin):
    """
    Represents a validated, committed assignment in the generated timetable.

    For multi-slot tasks (e.g., `duration == 2`), a single `ScheduledAssignment`
    records the full contiguous span in `slot_ids`, `periods`, and `slots`, while
    `slot_id` and `period` point to the starting slot for convenience.
    """
    task_id: str
    subject_id: str
    subject_name: str
    faculty_id: str
    faculty_name: str
    student_group: str
    day: str
    slot_id: str
    slot_ids: List[str]
    period: int
    periods: List[int]
    time_range: str
    room_id: str
    room_name: str
    room_type: str
    duration: int
    session_number: int = 1
    total_sessions: int = 1
    slots: List[TimeSlot] = field(default_factory=list)


@dataclass
class SchedulerStatistics(_DictCompatibleMixin):
    """
    Diagnostic and performance metrics recorded during a scheduling run.
    """
    nodes_explored: int = 0
    candidates_tested: int = 0
    backtracks: int = 0
    forward_check_prunings: int = 0
    execution_time_ms: float = 0.0
    tasks_count: int = 0
    search_limit_reached: bool = False


@dataclass
class ScheduleResult(_DictCompatibleMixin):
    """
    Structured return object produced by `generate_timetable()`.

    Attributes:
        success: True if all tasks were validly scheduled (or input task list was empty).
        status: Machine-readable status code (STATUS_SUCCESS, STATUS_EMPTY_TASKS,
                STATUS_INVALID_INPUT, STATUS_UNSATISFIABLE, STATUS_SEARCH_LIMIT_REACHED).
        timetable: List of `ScheduledAssignment` objects (empty if `success` is False).
        message: Clear, human-readable summary of the outcome or error reason.
        statistics: `SchedulerStatistics` instance with search metrics.
    """
    success: bool
    status: str
    timetable: List[ScheduledAssignment]
    message: str
    statistics: SchedulerStatistics


# ============================================================================
# Default Fallback Validator & Student 2 `constraints.py` Integration
# ============================================================================

def _resolve_validator(
    custom_validator: Optional[Callable[..., bool]] = None
) -> Callable[[SchedulingTask, TimeSlot, Room, List[ScheduledAssignment]], bool]:
    """
    Resolves the constraint validation function in the following priority order:
    1. Explicit `validator` callable passed to `generate_timetable()`.
    2. `constraints.is_valid_assignment` imported from Student 2's `constraints.py`.
    3. Built-in baseline validator `_default_is_valid_assignment` (used only if
       `constraints.py` is absent or still a placeholder stub returning None).
    """
    if custom_validator is not None:
        return custom_validator

    try:
        import constraints  # type: ignore
        if hasattr(constraints, "is_valid_assignment") and callable(constraints.is_valid_assignment):
            return constraints.is_valid_assignment
    except ImportError:
        pass

    return _default_is_valid_assignment


def _default_is_valid_assignment(
    task: Union[SchedulingTask, Dict[str, Any]],
    slot: Union[TimeSlot, Dict[str, Any]],
    room: Union[Room, Dict[str, Any]],
    timetable: Sequence[Union[ScheduledAssignment, Dict[str, Any]]],
) -> bool:
    """
    Authoritative-compatible baseline constraint validator implementing the standard
    contract between `scheduler.py` (Student 1) and `constraints.py` (Student 2).

    Validates:
    1. Room type compatibility (`task.room_type == room.room_type`).
    2. Room seating capacity (`room.capacity >= task.required_capacity`).
    3. Room equipment/resource requirements (`task.required_resources` subset of `room.resources`).
    4. Allowed room whitelist (`task.allowed_room_ids`) and allowed days (`task.allowed_days`).
    5. Faculty availability across all spanned slot IDs (`task.faculty_available_slot_ids`).
    6. Room availability across all spanned slot IDs (`room.available_slot_ids`).
    7. No faculty double-booking in any spanned slot.
    8. No room double-booking in any spanned slot.
    9. No student group double-booking in any spanned slot.
    10. No duplicate assignment of the same `task_id`.
    """
    consecutive_slots = task.get("consecutive_slots") if isinstance(task, dict) else task.consecutive_slots
    if consecutive_slots:
        spanned_slot_ids = [
            s["slot_id"] if isinstance(s, dict) else s.slot_id
            for s in consecutive_slots
        ]
        spanned_days = {
            s["day"] if isinstance(s, dict) else s.day
            for s in consecutive_slots
        }
        spanned_periods = [
            s["period"] if isinstance(s, dict) else s.period
            for s in consecutive_slots
        ]
    else:
        s_id = slot["slot_id"] if isinstance(slot, dict) else slot.slot_id
        s_day = slot["day"] if isinstance(slot, dict) else slot.day
        s_period = slot["period"] if isinstance(slot, dict) else slot.period
        spanned_slot_ids = [s_id]
        spanned_days = {s_day}
        spanned_periods = [s_period]

    duration = int(task["duration"] if isinstance(task, dict) else task.duration)
    if len(spanned_slot_ids) != duration:
        return False

    if len(spanned_days) != 1:
        return False
    for idx in range(1, len(spanned_periods)):
        if spanned_periods[idx] != spanned_periods[idx - 1] + 1:
            return False

    task_id = task["task_id"] if isinstance(task, dict) else task.task_id
    faculty_id = task["faculty_id"] if isinstance(task, dict) else task.faculty_id
    student_group = task["student_group"] if isinstance(task, dict) else task.student_group
    req_room_type = task.get("room_type", "classroom") if isinstance(task, dict) else task.room_type
    req_capacity = int(task.get("required_capacity", 0) if isinstance(task, dict) else task.required_capacity)
    req_resources = set(task.get("required_resources", []) if isinstance(task, dict) else task.required_resources)
    fac_avail = task.get("faculty_available_slot_ids") if isinstance(task, dict) else task.faculty_available_slot_ids
    allowed_rooms = task.get("allowed_room_ids") if isinstance(task, dict) else task.allowed_room_ids
    allowed_days = task.get("allowed_days") if isinstance(task, dict) else task.allowed_days

    room_id = room["room_id"] if isinstance(room, dict) else room.room_id
    room_type = room.get("room_type", "classroom") if isinstance(room, dict) else room.room_type
    room_capacity = int(room.get("capacity", 0) if isinstance(room, dict) else room.capacity)
    room_resources = set(room.get("resources", []) if isinstance(room, dict) else room.resources)
    room_avail = room.get("available_slot_ids") if isinstance(room, dict) else room.available_slot_ids

    if req_room_type and room_type and req_room_type != room_type:
        return False
    if room_capacity < req_capacity:
        return False
    if not req_resources.issubset(room_resources):
        return False
    if allowed_rooms is not None and room_id not in allowed_rooms:
        return False
    slot_day = slot["day"] if isinstance(slot, dict) else slot.day
    if allowed_days is not None and slot_day not in allowed_days:
        return False

    if fac_avail is not None:
        fac_avail_set = set(fac_avail)
        if not all(sid in fac_avail_set for sid in spanned_slot_ids):
            return False

    if room_avail is not None:
        room_avail_set = set(room_avail)
        if not all(sid in room_avail_set for sid in spanned_slot_ids):
            return False

    spanned_set = set(spanned_slot_ids)
    for existing in timetable:
        ex_task_id = existing["task_id"] if isinstance(existing, dict) else existing.task_id
        if ex_task_id == task_id:
            return False

        ex_slot_ids = (
            existing.get("slot_ids") or [existing["slot_id"]]
            if isinstance(existing, dict)
            else (existing.slot_ids or [existing.slot_id])
        )
        if not spanned_set.intersection(ex_slot_ids):
            continue

        ex_faculty_id = existing["faculty_id"] if isinstance(existing, dict) else existing.faculty_id
        ex_room_id = existing["room_id"] if isinstance(existing, dict) else existing.room_id
        ex_group = existing["student_group"] if isinstance(existing, dict) else existing.student_group

        if ex_faculty_id == faculty_id:
            return False
        if ex_room_id == room_id:
            return False
        if ex_group == student_group:
            return False

    return True


# ============================================================================
# Input Normalization and Validation Helpers
# ============================================================================

def expand_subject_requirements(
    subjects_or_tasks: Sequence[Union[SchedulingTask, Dict[str, Any]]]
) -> List[SchedulingTask]:
    """
    Converts a list of subject requirements or task definitions into individual
    `SchedulingTask` session objects without mutating the caller's input.
    """
    expanded: List[SchedulingTask] = []
    seen_task_ids: Set[str] = set()

    for idx, item in enumerate(subjects_or_tasks):
        if isinstance(item, SchedulingTask):
            raw = item.to_dict()
        elif isinstance(item, dict):
            raw = copy.deepcopy(item)
        else:
            raise ValueError(
                f"Task at index {idx} must be a SchedulingTask or dict, got {type(item).__name__}."
            )

        subject_id = str(raw.get("subject_id") or raw.get("subject") or "").strip()
        subject_name = str(raw.get("subject_name") or raw.get("subject") or subject_id).strip()
        faculty_id = str(raw.get("faculty_id") or raw.get("faculty") or "").strip()
        faculty_name = str(raw.get("faculty_name") or raw.get("faculty") or faculty_id).strip()
        student_group = str(raw.get("student_group") or raw.get("group") or "").strip()

        if not subject_id:
            raise ValueError(f"Task at index {idx} is missing required field 'subject_id' (or 'subject').")
        if not faculty_id:
            raise ValueError(f"Task at index {idx} ('{subject_id}') is missing required field 'faculty_id' (or 'faculty').")
        if not student_group:
            raise ValueError(f"Task at index {idx} ('{subject_id}') is missing required field 'student_group' (or 'group').")

        duration_raw = raw.get("duration", 1)
        if not isinstance(duration_raw, int) or isinstance(duration_raw, bool) or duration_raw < 1:
            raise ValueError(
                f"Task '{subject_id}' at index {idx} has invalid 'duration': {duration_raw}. Must be an integer >= 1."
            )
        duration = duration_raw

        sessions_raw = raw.get("required_sessions", raw.get("weekly_lectures", 1))
        if not isinstance(sessions_raw, int) or isinstance(sessions_raw, bool) or sessions_raw < 1:
            raise ValueError(
                f"Task '{subject_id}' at index {idx} has invalid 'required_sessions': {sessions_raw}. Must be an integer >= 1."
            )

        req_capacity = raw.get("required_capacity", 0)
        if not isinstance(req_capacity, int) or isinstance(req_capacity, bool) or req_capacity < 0:
            raise ValueError(
                f"Task '{subject_id}' at index {idx} has invalid 'required_capacity': {req_capacity}."
            )

        room_type = str(raw.get("room_type") or ("lab" if raw.get("is_lab") else "classroom")).strip()
        req_resources = list(raw.get("required_resources") or [])
        fac_avail = (
            list(raw["faculty_available_slot_ids"])
            if raw.get("faculty_available_slot_ids") is not None
            else None
        )
        allowed_rooms = (
            list(raw["allowed_room_ids"])
            if raw.get("allowed_room_ids") is not None
            else None
        )
        allowed_days = (
            list(raw["allowed_days"])
            if raw.get("allowed_days") is not None
            else None
        )

        base_task_id = str(raw.get("task_id") or f"{subject_id}_{student_group}").strip()

        for session_num in range(1, sessions_raw + 1):
            if sessions_raw == 1 and raw.get("task_id"):
                task_id = base_task_id
            else:
                task_id = f"{base_task_id}_S{session_num}"

            if task_id in seen_task_ids:
                suffix = 2
                while f"{task_id}_{suffix}" in seen_task_ids:
                    suffix += 1
                task_id = f"{task_id}_{suffix}"
            seen_task_ids.add(task_id)

            expanded.append(
                SchedulingTask(
                    task_id=task_id,
                    subject_id=subject_id,
                    subject_name=subject_name,
                    faculty_id=faculty_id,
                    faculty_name=faculty_name,
                    student_group=student_group,
                    duration=duration,
                    room_type=room_type,
                    required_capacity=req_capacity,
                    required_resources=req_resources,
                    faculty_available_slot_ids=fac_avail,
                    allowed_room_ids=allowed_rooms,
                    allowed_days=allowed_days,
                    session_number=int(raw.get("session_number", session_num)) if sessions_raw == 1 else session_num,
                    total_sessions=int(raw.get("total_sessions", sessions_raw)),
                )
            )

    return expanded


def _normalize_slots(slots: Sequence[Union[TimeSlot, Dict[str, Any]]]) -> List[TimeSlot]:
    """
    Validates and normalizes raw time slot definitions into `TimeSlot` objects
    without mutating caller state.
    """
    normalized: List[TimeSlot] = []
    seen_ids: Set[str] = set()
    seen_day_period: Set[Tuple[str, int]] = set()

    for idx, item in enumerate(slots):
        if isinstance(item, TimeSlot):
            raw = item.to_dict()
        elif isinstance(item, dict):
            raw = copy.deepcopy(item)
        else:
            raise ValueError(
                f"Slot at index {idx} must be a TimeSlot or dict, got {type(item).__name__}."
            )

        slot_id = str(raw.get("slot_id") or "").strip()
        day = str(raw.get("day") or "").strip()
        period = raw.get("period")
        time_range = str(raw.get("time_range") or raw.get("label") or "").strip()

        if not slot_id:
            raise ValueError(f"Slot at index {idx} is missing required field 'slot_id'.")
        if not day:
            raise ValueError(f"Slot '{slot_id}' at index {idx} is missing required field 'day'.")
        if not isinstance(period, int) or isinstance(period, bool) or period < 1:
            raise ValueError(
                f"Slot '{slot_id}' at index {idx} has invalid 'period': {period}. Must be an integer >= 1."
            )

        if slot_id in seen_ids:
            raise ValueError(f"Duplicate slot_id '{slot_id}' detected in slots input.")
        if (day, period) in seen_day_period:
            raise ValueError(f"Duplicate (day='{day}', period={period}) detected in slots input.")

        seen_ids.add(slot_id)
        seen_day_period.add((day, period))

        normalized.append(
            TimeSlot(
                slot_id=slot_id,
                day=day,
                period=period,
                time_range=time_range,
            )
        )

    return normalized


def _normalize_rooms(rooms: Sequence[Union[Room, Dict[str, Any]]]) -> List[Room]:
    """
    Validates and normalizes raw classroom/laboratory definitions into `Room` objects
    without mutating caller state.
    """
    normalized: List[Room] = []
    seen_ids: Set[str] = set()

    for idx, item in enumerate(rooms):
        if isinstance(item, Room):
            raw = item.to_dict()
        elif isinstance(item, dict):
            raw = copy.deepcopy(item)
        else:
            raise ValueError(
                f"Room at index {idx} must be a Room or dict, got {type(item).__name__}."
            )

        room_id = str(raw.get("room_id") or "").strip()
        if not room_id:
            raise ValueError(f"Room at index {idx} is missing required field 'room_id'.")
        if room_id in seen_ids:
            raise ValueError(f"Duplicate room_id '{room_id}' detected in rooms input.")
        seen_ids.add(room_id)

        name = str(raw.get("name") or room_id).strip()
        room_type = str(raw.get("room_type") or "classroom").strip()
        capacity = raw.get("capacity", 60)
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError(f"Room '{room_id}' has invalid 'capacity': {capacity}. Must be an integer > 0.")

        resources = list(raw.get("resources") or [])
        avail_slots = (
            list(raw["available_slot_ids"])
            if raw.get("available_slot_ids") is not None
            else None
        )

        normalized.append(
            Room(
                room_id=room_id,
                name=name,
                room_type=room_type,
                capacity=capacity,
                resources=resources,
                available_slot_ids=avail_slots,
            )
        )

    return normalized


# ============================================================================
# Candidate Generation & Heuristic Helpers
# ============================================================================

@dataclass(frozen=True)
class _CandidatePlacement:
    """
    Internal immutable representation of a candidate (slot_span, room) option
    for a specific `SchedulingTask`.
    """
    start_slot: TimeSlot
    spanned_slots: Tuple[TimeSlot, ...]
    spanned_slot_ids: Tuple[str, ...]
    room: Room


def _build_consecutive_slot_blocks(
    slots: List[TimeSlot], duration: int
) -> List[Tuple[TimeSlot, ...]]:
    """
    Groups available `TimeSlot`s by day, sorts them by `period`, and finds all
    contiguous sequences of length `duration` where `period` increases by +1
    at each step.
    """
    if duration <= 0 or duration > len(slots):
        return []

    by_day: Dict[str, List[TimeSlot]] = {}
    day_order: List[str] = []
    for s in slots:
        if s.day not in by_day:
            by_day[s.day] = []
            day_order.append(s.day)
        by_day[s.day].append(s)

    blocks: List[Tuple[TimeSlot, ...]] = []
    for day in day_order:
        day_slots = sorted(by_day[day], key=lambda x: x.period)
        if len(day_slots) < duration:
            continue
        for i in range(len(day_slots) - duration + 1):
            window = day_slots[i : i + duration]
            is_contiguous = all(
                window[j].period == window[j - 1].period + 1
                for j in range(1, len(window))
            )
            if is_contiguous:
                blocks.append(tuple(window))

    return blocks


def _invoke_validator(
    validator: Callable[..., bool],
    task: SchedulingTask,
    candidate: _CandidatePlacement,
    timetable: List[ScheduledAssignment],
) -> bool:
    """
    Calls the external or default validator with `task`, `start_slot`, `room`,
    and the current `timetable`.

    For multi-slot tasks (`duration > 1`), `task.consecutive_slots` is populated
    with the candidate's contiguous `TimeSlot` sequence before calling `validator`,
    and we also ensure that if a custom single-slot validator from Student 2 only
    inspects `slot.slot_id` one slot at a time, it holds across every spanned slot
    in `candidate.spanned_slots` as well as core non-overlap invariants.
    """
    task.consecutive_slots = list(candidate.spanned_slots)
    try:
        if not validator(task, candidate.start_slot, candidate.room, timetable):
            return False

        if task.duration > 1:
            if validator is not _default_is_valid_assignment:
                for sub_slot in candidate.spanned_slots[1:]:
                    if not validator(task, sub_slot, candidate.room, timetable):
                        return False
                spanned_set = set(candidate.spanned_slot_ids)
                for existing in timetable:
                    if spanned_set.intersection(existing.slot_ids):
                        if (
                            existing.faculty_id == task.faculty_id
                            or existing.room_id == candidate.room.room_id
                            or existing.student_group == task.student_group
                        ):
                            return False
        return True
    finally:
        task.consecutive_slots = []


def _invoke_slot_scorer(
    slot_scorer: Callable[..., float],
    task: SchedulingTask,
    candidate: _CandidatePlacement,
    timetable: List[ScheduledAssignment],
) -> float:
    """
    Evaluates a candidate placement's soft-preference score using `slot_scorer`
    and the current partial `timetable`. Populates `task.consecutive_slots` during
    evaluation so multi-period sessions (labs) can score all occupied periods.
    """
    task.consecutive_slots = list(candidate.spanned_slots)
    try:
        try:
            return float(slot_scorer(task, candidate.start_slot, candidate.room, timetable))
        except TypeError:
            return float(slot_scorer(task, candidate.start_slot, timetable))
    finally:
        task.consecutive_slots = []


def _precompute_initial_domains(
    tasks: List[SchedulingTask],
    slots: List[TimeSlot],
    rooms: List[Room],
    validator: Callable[..., bool],
    stats: SchedulerStatistics,
) -> Dict[str, List[_CandidatePlacement]]:
    """
    Computes the initial static domain of valid `(slot_block, room)` placements
    for each task against an empty timetable, ordered deterministically using a
    Least-Constraining-Value (LCV) inspired tie-breaker.
    """
    blocks_by_duration: Dict[int, List[Tuple[TimeSlot, ...]]] = {}
    raw_domains: Dict[str, List[_CandidatePlacement]] = {}
    slot_demand_count: Dict[str, int] = {s.slot_id: 0 for s in slots}
    room_demand_count: Dict[str, int] = {r.room_id: 0 for r in rooms}

    empty_timetable: List[ScheduledAssignment] = []

    for task in tasks:
        if task.duration not in blocks_by_duration:
            blocks_by_duration[task.duration] = _build_consecutive_slot_blocks(slots, task.duration)

        candidate_blocks = blocks_by_duration[task.duration]
        valid_candidates: List[_CandidatePlacement] = []

        for block in candidate_blocks:
            spanned_ids = tuple(s.slot_id for s in block)
            for room in rooms:
                cand = _CandidatePlacement(
                    start_slot=block[0],
                    spanned_slots=block,
                    spanned_slot_ids=spanned_ids,
                    room=room,
                )
                stats.candidates_tested += 1
                if _invoke_validator(validator, task, cand, empty_timetable):
                    valid_candidates.append(cand)
                    for sid in spanned_ids:
                        slot_demand_count[sid] = slot_demand_count.get(sid, 0) + 1
                    room_demand_count[room.room_id] = room_demand_count.get(room.room_id, 0) + 1

        raw_domains[task.task_id] = valid_candidates

    slot_index = {s.slot_id: i for i, s in enumerate(slots)}
    room_index = {r.room_id: i for i, r in enumerate(rooms)}

    ordered_domains: Dict[str, List[_CandidatePlacement]] = {}
    for task in tasks:
        cands = raw_domains[task.task_id]
        ordered_domains[task.task_id] = sorted(
            cands,
            key=lambda c: (
                sum(slot_demand_count.get(sid, 0) for sid in c.spanned_slot_ids),
                max(0, c.room.capacity - task.required_capacity),
                room_demand_count.get(c.room.room_id, 0),
                slot_index.get(c.start_slot.slot_id, 0),
                room_index.get(c.room.room_id, 0),
            ),
        )

    return ordered_domains


def _select_unassigned_task_mcv(
    unassigned_tasks: List[SchedulingTask],
    current_domains: Dict[str, List[_CandidatePlacement]],
    faculty_workload: Dict[str, int],
    group_workload: Dict[str, int],
) -> SchedulingTask:
    """
    Most Constrained Variable (MCV / Minimum Remaining Values) heuristic with
    Degree tie-breaking:
    1. Fewest remaining valid candidate placements (`len(current_domains[task_id])`).
    2. Longest session duration (`-task.duration`, prioritizing multi-slot labs).
    3. Specific room type requirements (`0` if lab/specialized else `1`).
    4. Highest faculty/student-group contention (`-(faculty_workload + group_workload)`).
    5. Canonical `task_id` ordering for strict determinism.
    """
    return min(
        unassigned_tasks,
        key=lambda t: (
            len(current_domains[t.task_id]),
            -t.duration,
            0 if t.room_type != "classroom" else 1,
            -(faculty_workload.get(t.faculty_id, 0) + group_workload.get(t.student_group, 0)),
            t.task_id,
        ),
    )


# ============================================================================
# Public Scheduling Interface
# ============================================================================

def generate_timetable(
    tasks: Sequence[Union[SchedulingTask, Dict[str, Any]]],
    slots: Sequence[Union[TimeSlot, Dict[str, Any]]],
    rooms: Sequence[Union[Room, Dict[str, Any]]],
    validator: Optional[Callable[..., bool]] = None,
    max_nodes: Optional[int] = 50_000,
    enable_forward_checking: bool = True,
    slot_scorer: Optional[Callable[..., float]] = None,
) -> ScheduleResult:
    """
    Generates a conflict-free college timetable using Constraint Satisfaction
    and Recursive Backtracking.

    Args:
        tasks: Sequence of `SchedulingTask` objects or dicts (supports both individual
               session tasks and unexpanded subject requirement dicts containing
               `required_sessions` / `weekly_lectures`).
        slots: Sequence of `TimeSlot` objects or dicts representing available periods.
        rooms: Sequence of `Room` objects or dicts representing classrooms and labs.
        validator: Optional validation callback with signature
                   `is_valid_assignment(task, slot, room, timetable) -> bool`.
                   Defaults to `constraints.is_valid_assignment` if available, or
                   the built-in baseline validator.
        max_nodes: Optional safeguard limit on recursive search nodes explored.
                   If reached, stops cleanly with `STATUS_SEARCH_LIMIT_REACHED`
                   without falsely claiming mathematical impossibility.
        enable_forward_checking: When True (default), prunes candidate domains of
                                 unassigned tasks after each tentative assignment
                                 and backtracks immediately on any domain wipeout.
        slot_scorer: Optional soft-preference scoring callback (e.g., BBN scorer)
                     used inside `_backtrack()` to rank valid candidates for the
                     selected task from highest score to lowest score using the
                     current partial timetable, preserving existing order on ties.

    Returns:
        `ScheduleResult` containing `success`, `status`, `timetable`, `message`,
        and `statistics`.
    """
    start_time = time.perf_counter()
    stats = SchedulerStatistics()

    if tasks is None or not isinstance(tasks, (list, tuple)):
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Invalid input: 'tasks' must be a list or sequence of task definitions.",
            statistics=stats,
        )
    if slots is None or not isinstance(slots, (list, tuple)):
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Invalid input: 'slots' must be a list or sequence of time slots.",
            statistics=stats,
        )
    if rooms is None or not isinstance(rooms, (list, tuple)):
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Invalid input: 'rooms' must be a list or sequence of rooms.",
            statistics=stats,
        )
    if max_nodes is not None and (not isinstance(max_nodes, int) or isinstance(max_nodes, bool) or max_nodes < 1):
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message=f"Invalid input: 'max_nodes' must be a positive integer or None, got {max_nodes}.",
            statistics=stats,
        )
    if slot_scorer is not None and not callable(slot_scorer):
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Invalid input: 'slot_scorer' must be a callable or None.",
            statistics=stats,
        )

    try:
        expanded_tasks = expand_subject_requirements(tasks)
        normalized_slots = _normalize_slots(slots)
        normalized_rooms = _normalize_rooms(rooms)
    except ValueError as exc:
        stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message=f"Invalid input schema: {exc}",
            statistics=stats,
        )

    stats.tasks_count = len(expanded_tasks)

    if len(expanded_tasks) == 0:
        stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return ScheduleResult(
            success=True,
            status=STATUS_EMPTY_TASKS,
            timetable=[],
            message="No scheduling tasks were supplied. Returned an empty valid timetable.",
            statistics=stats,
        )

    if len(normalized_slots) == 0:
        stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Cannot schedule tasks: no available time slots were provided.",
            statistics=stats,
        )

    if len(normalized_rooms) == 0:
        stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return ScheduleResult(
            success=False,
            status=STATUS_INVALID_INPUT,
            timetable=[],
            message="Cannot schedule tasks: no available classrooms or laboratories were provided.",
            statistics=stats,
        )

    total_required_slot_periods = sum(t.duration for t in expanded_tasks)
    max_total_room_periods = len(normalized_slots) * len(normalized_rooms)
    if total_required_slot_periods > max_total_room_periods:
        stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        return ScheduleResult(
            success=False,
            status=STATUS_UNSATISFIABLE,
            timetable=[],
            message=(
                f"Unsatisfiable schedule: tasks require {total_required_slot_periods} total "
                f"room-periods, which exceeds the maximum capacity of {max_total_room_periods} "
                f"({len(normalized_slots)} slots x {len(normalized_rooms)} rooms)."
            ),
            statistics=stats,
        )

    group_periods: Dict[str, int] = {}
    faculty_periods: Dict[str, int] = {}
    for t in expanded_tasks:
        group_periods[t.student_group] = group_periods.get(t.student_group, 0) + t.duration
        faculty_periods[t.faculty_id] = faculty_periods.get(t.faculty_id, 0) + t.duration

    for grp, req_p in group_periods.items():
        if req_p > len(normalized_slots):
            stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            return ScheduleResult(
                success=False,
                status=STATUS_UNSATISFIABLE,
                timetable=[],
                message=(
                    f"Unsatisfiable schedule: student group '{grp}' requires {req_p} periods "
                    f"per week, but only {len(normalized_slots)} time slots exist."
                ),
                statistics=stats,
            )

    for fac, req_p in faculty_periods.items():
        if req_p > len(normalized_slots):
            stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            return ScheduleResult(
                success=False,
                status=STATUS_UNSATISFIABLE,
                timetable=[],
                message=(
                    f"Unsatisfiable schedule: faculty member '{fac}' is assigned {req_p} periods "
                    f"per week, which exceeds the {len(normalized_slots)} available time slots."
                ),
                statistics=stats,
            )

    active_validator = _resolve_validator(validator)
    initial_domains = _precompute_initial_domains(
        expanded_tasks, normalized_slots, normalized_rooms, active_validator, stats
    )

    for t in expanded_tasks:
        if len(initial_domains[t.task_id]) == 0:
            stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            return ScheduleResult(
                success=False,
                status=STATUS_UNSATISFIABLE,
                timetable=[],
                message=(
                    f"Unsatisfiable schedule: task '{t.task_id}' (Subject: '{t.subject_name}', "
                    f"Faculty: '{t.faculty_id}', Group: '{t.student_group}', Duration: {t.duration}) "
                    f"has zero valid (slot, room) assignments satisfying initial constraints."
                ),
                statistics=stats,
            )

    timetable: List[ScheduledAssignment] = []

    def _backtrack(
        unassigned: List[SchedulingTask],
        domains: Dict[str, List[_CandidatePlacement]],
    ) -> bool:
        if not unassigned:
            return True

        if max_nodes is not None and stats.nodes_explored >= max_nodes:
            stats.search_limit_reached = True
            return False

        stats.nodes_explored += 1

        task = _select_unassigned_task_mcv(
            unassigned, domains, faculty_periods, group_periods
        )
        remaining_tasks = [t for t in unassigned if t.task_id != task.task_id]

        candidates = domains[task.task_id]
        if slot_scorer is not None and len(candidates) > 1:
            scored_candidates = [
                (_invoke_slot_scorer(slot_scorer, task, cand, timetable), idx, cand)
                for idx, cand in enumerate(candidates)
            ]
            scored_candidates.sort(key=lambda item: (-item[0], item[1]))
            candidates = [item[2] for item in scored_candidates]

        for candidate in candidates:
            if max_nodes is not None and stats.nodes_explored > max_nodes:
                stats.search_limit_reached = True
                return False

            stats.candidates_tested += 1

            if not _invoke_validator(active_validator, task, candidate, timetable):
                continue

            assignment = ScheduledAssignment(
                task_id=task.task_id,
                subject_id=task.subject_id,
                subject_name=task.subject_name,
                faculty_id=task.faculty_id,
                faculty_name=task.faculty_name,
                student_group=task.student_group,
                day=candidate.start_slot.day,
                slot_id=candidate.start_slot.slot_id,
                slot_ids=list(candidate.spanned_slot_ids),
                period=candidate.start_slot.period,
                periods=[s.period for s in candidate.spanned_slots],
                time_range=candidate.start_slot.time_range,
                room_id=candidate.room.room_id,
                room_name=candidate.room.name,
                room_type=candidate.room.room_type,
                duration=task.duration,
                session_number=task.session_number,
                total_sessions=task.total_sessions,
                slots=list(candidate.spanned_slots),
            )
            timetable.append(assignment)

            if enable_forward_checking and remaining_tasks:
                next_domains: Dict[str, List[_CandidatePlacement]] = {}
                domain_wipeout = False

                occupied_slots = set(candidate.spanned_slot_ids)
                for rem_task in remaining_tasks:
                    shares_entity = (
                        rem_task.faculty_id == task.faculty_id
                        or rem_task.student_group == task.student_group
                    )
                    filtered_cands: List[_CandidatePlacement] = []
                    for rem_cand in domains[rem_task.task_id]:
                        if occupied_slots.intersection(rem_cand.spanned_slot_ids):
                            if shares_entity or rem_cand.room.room_id == candidate.room.room_id:
                                continue
                            stats.candidates_tested += 1
                            if not _invoke_validator(active_validator, rem_task, rem_cand, timetable):
                                continue
                        elif rem_task.subject_id == task.subject_id and rem_task.student_group == task.student_group:
                            if rem_cand.start_slot.day == candidate.start_slot.day:
                                stats.candidates_tested += 1
                                if not _invoke_validator(active_validator, rem_task, rem_cand, timetable):
                                    continue

                        filtered_cands.append(rem_cand)

                    if not filtered_cands:
                        domain_wipeout = True
                        stats.forward_check_prunings += 1
                        break
                    next_domains[rem_task.task_id] = filtered_cands

                if not domain_wipeout:
                    if _backtrack(remaining_tasks, next_domains):
                        return True
            else:
                if _backtrack(remaining_tasks, domains):
                    return True

            timetable.pop()
            stats.backtracks += 1

            if stats.search_limit_reached:
                return False

        return False

    solved = _backtrack(expanded_tasks, initial_domains)
    stats.execution_time_ms = round((time.perf_counter() - start_time) * 1000.0, 3)

    if solved and len(timetable) == len(expanded_tasks):
        return ScheduleResult(
            success=True,
            status=STATUS_SUCCESS,
            timetable=timetable,
            message=(
                f"Successfully generated a conflict-free timetable for all "
                f"{len(timetable)} scheduled sessions."
            ),
            statistics=stats,
        )

    timetable.clear()

    if stats.search_limit_reached:
        return ScheduleResult(
            success=False,
            status=STATUS_SEARCH_LIMIT_REACHED,
            timetable=[],
            message=(
                f"Search stopped because the configured limit of {max_nodes} search nodes "
                f"was reached before a complete timetable could be verified. "
                f"A valid solution may or may not exist if the limit is increased."
            ),
            statistics=stats,
        )

    return ScheduleResult(
        success=False,
        status=STATUS_UNSATISFIABLE,
        timetable=[],
        message=(
            "No valid timetable exists that satisfies all scheduling constraints "
            f"(exhausted {stats.nodes_explored} search nodes and {stats.backtracks} backtracks)."
        ),
        statistics=stats,
    )