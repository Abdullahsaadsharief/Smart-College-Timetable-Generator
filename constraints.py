"""
constraints.py — Constraint Validation and Conflict Detection Module (Student 2)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Responsibilities implemented in this module:
1. Authoritative candidate assignment validation (`is_valid_assignment`) compatible
   with both Student 1's `scheduler.py` (4-arg or 5-arg call) and Student 3's `app.py`.
2. Granular constraint validators:
   - `check_faculty_availability`: Faculty existence, slot availability, and clash detection.
   - `check_room_availability`: Room existence, slot availability, capacity, type,
     equipment resources, and room clash detection.
   - `check_group_conflict`: Student-group simultaneous class conflict detection.
   - `check_lab_constraints`: Multi-slot laboratory consecutive period validation,
     working-hours containment, lab room suitability, and conflict checks across all spanned periods.
3. Subject-wise weekly lecture/laboratory session allocation validation
   (`check_subject_session_allocation`).
4. Complete, independent timetable verification (`validate_timetable`) that collects
   all scheduling conflicts, duplicate sessions, missing/extra sessions, and invalid placements.
5. Pre-scheduling input schema & consistency validation (`validate_input_data`) with
   clear, actionable diagnostic messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


# ============================================================================
# Structured Validation Result Classes (Attribute + Dict Compatible)
# ============================================================================

@dataclass
class ValidationIssue:
    """
    Represents a single human-readable constraint violation or input error.
    """
    code: str
    message: str
    category: str = "constraint"
    entity_id: str = ""

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "category": self.category,
            "entity_id": self.entity_id,
        }

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


@dataclass
class ValidationReport:
    """
    Structured result returned by `validate_input_data()` and `validate_timetable()`.

    Supports both attribute access (`report.is_valid`, `report.issues`, `report.errors`)
    and dictionary access (`report["is_valid"]`, `report["valid"]`, `report["issues"]`,
    `report["errors"]`) as well as truthiness evaluation (`if report:`).
    """
    is_valid: bool
    issues: List[ValidationIssue] = field(default_factory=list)
    summary: str = ""

    @property
    def valid(self) -> bool:
        return self.is_valid

    @property
    def errors(self) -> List[str]:
        return [issue.message for issue in self.issues]

    @property
    def issue_codes(self) -> List[str]:
        return [issue.code for issue in self.issues]

    def __bool__(self) -> bool:
        return self.is_valid

    def __getitem__(self, key: str) -> Any:
        if key in ("is_valid", "valid", "success"):
            return self.is_valid
        if key == "issues":
            return self.issues
        if key in ("errors", "messages"):
            return self.errors
        if key == "issue_codes":
            return self.issue_codes
        if key == "summary":
            return self.summary
        raise KeyError(f"Key '{key}' not found in ValidationReport")

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "valid": self.is_valid,
            "summary": self.summary,
            "errors": self.errors,
            "issue_codes": self.issue_codes,
            "issues": [i.to_dict() for i in self.issues],
        }


# ============================================================================
# Internal Field Accessors (Bridging Student 1 & Student 2 Naming Conventions)
# ============================================================================

def _get_val(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safely extracts the first non-None attribute or dict key from `obj`."""
    if obj is None:
        return default
    for k in keys:
        if isinstance(obj, dict):
            if k in obj and obj[k] is not None:
                return obj[k]
        else:
            if hasattr(obj, k):
                val = getattr(obj, k)
                if val is not None:
                    return val
    return default


def _get_task_id(task: Any) -> str:
    return str(_get_val(task, "task_id", "id", default="")).strip()


def _get_subject_id(task: Any) -> str:
    return str(_get_val(task, "subject_id", "subject", "id", default="")).strip()


def _get_faculty_id(task: Any) -> str:
    return str(_get_val(task, "faculty_id", "faculty", default="")).strip()


def _get_group_id(task: Any) -> str:
    return str(_get_val(task, "group_id", "student_group", "group", default="")).strip()


def _get_duration(task: Any) -> int:
    val = _get_val(task, "duration", default=1)
    if isinstance(val, bool) or not isinstance(val, int):
        try:
            return int(val)
        except (TypeError, ValueError):
            return -1
    return val


def _get_required_room_type(task: Any) -> str:
    rt = _get_val(task, "required_room_type", "room_type", default=None)
    if rt:
        return str(rt).strip().lower()
    if _get_val(task, "is_lab", default=False):
        return "lab"
    return "classroom"


def _get_required_capacity(task: Any) -> int:
    val = _get_val(task, "required_capacity", "capacity", default=0)
    if isinstance(val, bool) or not isinstance(val, int):
        try:
            return int(val)
        except (TypeError, ValueError):
            return 0
    return val


def _get_required_resources(task: Any) -> Set[str]:
    res = _get_val(task, "required_resources", "resources", default=[])
    if not res:
        return set()
    return {str(r).strip().lower() for r in res}


def _get_slot_id(slot: Any) -> str:
    if isinstance(slot, str):
        return slot.strip()
    return str(_get_val(slot, "slot_id", "id", default="")).strip()


def _get_slot_day(slot: Any) -> str:
    return str(_get_val(slot, "day", default="")).strip()


def _get_slot_period(slot: Any) -> Optional[int]:
    val = _get_val(slot, "period", "order", default=None)
    if val is not None and not isinstance(val, bool) and isinstance(val, int):
        return val
    return None


def _get_slot_times(slot: Any) -> Tuple[Optional[str], Optional[str]]:
    start = _get_val(slot, "start", "start_time", default=None)
    end = _get_val(slot, "end", "end_time", default=None)
    if start and end:
        return str(start).strip(), str(end).strip()
    time_range = _get_val(slot, "time_range", "label", default="")
    if isinstance(time_range, str) and "-" in time_range:
        parts = [p.strip() for p in time_range.split("-", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return parts[0], parts[1]
    return None, None


def _parse_hhmm(time_str: Optional[str]) -> Optional[int]:
    """Parses 'HH:MM' 24-hour string into minutes since midnight, or None if invalid."""
    if not time_str or not isinstance(time_str, str):
        return None
    try:
        dt = datetime.strptime(time_str.strip(), "%H:%M")
        return dt.hour * 60 + dt.minute
    except ValueError:
        return None


def _get_room_id(room: Any) -> str:
    if isinstance(room, str):
        return room.strip()
    return str(_get_val(room, "room_id", "id", default="")).strip()


def _get_room_type(room: Any) -> str:
    rt = str(_get_val(room, "room_type", "type", default="classroom")).strip().lower()
    if rt in ("laboratory", "computer_lab", "science_lab"):
        return "lab"
    return rt


def _get_room_capacity(room: Any) -> int:
    val = _get_val(room, "capacity", default=0)
    if isinstance(val, bool) or not isinstance(val, int):
        try:
            return int(val)
        except (TypeError, ValueError):
            return 0
    return val


def _get_room_resources(room: Any) -> Set[str]:
    res = _get_val(room, "resources", "equipment", default=[])
    if not res:
        return set()
    return {str(r).strip().lower() for r in res}


def _normalize_room_type_label(room_type: str) -> str:
    rt = room_type.strip().lower()
    if rt in ("laboratory", "lab", "computer_lab", "science_lab"):
        return "lab"
    return rt


def _extract_existing_slot_ids(entry: Any) -> List[str]:
    """Extracts all occupied slot IDs from a scheduled assignment record in `timetable`."""
    slot_ids = _get_val(entry, "slot_ids", "occupied_slots", default=None)
    if isinstance(slot_ids, (list, tuple, set)) and slot_ids:
        return [str(s).strip() for s in slot_ids]

    slots_objs = _get_val(entry, "slots", "consecutive_slots", default=None)
    if isinstance(slots_objs, (list, tuple)) and slots_objs:
        return [_get_slot_id(s) for s in slots_objs]

    single = _get_val(entry, "slot_id", "slot", default=None)
    if single is not None:
        if isinstance(single, (list, tuple)):
            return [_get_slot_id(s) for s in single]
        if isinstance(single, dict) or hasattr(single, "slot_id") or hasattr(single, "id"):
            return [_get_slot_id(single)]
        return [str(single).strip()]
    return []


def _build_lookup_maps(
    data: Optional[Dict[str, Any]]
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Constructs read-only lookup dictionaries `(slots_map, rooms_map, faculty_map, subjects_map)`
    from optional `data` dictionary without mutating `data`.
    """
    if not data or not isinstance(data, dict):
        return {}, {}, {}, {}

    slots_raw = data.get("slots") or data.get("time_slots") or []
    rooms_raw = data.get("rooms") or []
    faculty_raw = data.get("faculty") or data.get("faculties") or []
    subjects_raw = data.get("subjects") or []

    slots_map: Dict[str, Any] = {}
    if isinstance(slots_raw, dict):
        slots_map = dict(slots_raw)
    elif isinstance(slots_raw, (list, tuple)):
        for s in slots_raw:
            sid = _get_slot_id(s)
            if sid:
                slots_map[sid] = s

    rooms_map: Dict[str, Any] = {}
    if isinstance(rooms_raw, dict):
        rooms_map = dict(rooms_raw)
    elif isinstance(rooms_raw, (list, tuple)):
        for r in rooms_raw:
            rid = _get_room_id(r)
            if rid:
                rooms_map[rid] = r

    faculty_map: Dict[str, Any] = {}
    if isinstance(faculty_raw, dict):
        faculty_map = dict(faculty_raw)
    elif isinstance(faculty_raw, (list, tuple)):
        for f in faculty_raw:
            fid = str(_get_val(f, "faculty_id", "id", default="")).strip()
            if fid:
                faculty_map[fid] = f

    subjects_map: Dict[str, Any] = {}
    if isinstance(subjects_raw, dict):
        subjects_map = dict(subjects_raw)
    elif isinstance(subjects_raw, (list, tuple)):
        for sub in subjects_raw:
            sub_id = str(_get_val(sub, "subject_id", "id", default="")).strip()
            if sub_id:
                subjects_map[sub_id] = sub

    return slots_map, rooms_map, faculty_map, subjects_map


def _are_two_slots_consecutive(
    prev_slot: Any,
    curr_slot: Any,
    all_slots_on_day: Optional[List[Any]] = None,
) -> bool:
    """
    Determines whether `curr_slot` immediately follows `prev_slot` on the same working day
    using explicit period indices and/or start/end timestamps. Never assumes that list
    order alone implies consecutiveness.
    """
    day1 = _get_slot_day(prev_slot)
    day2 = _get_slot_day(curr_slot)
    if not day1 or not day2 or day1.lower() != day2.lower():
        return False

    p1 = _get_slot_period(prev_slot)
    p2 = _get_slot_period(curr_slot)

    s1_start, s1_end = _get_slot_times(prev_slot)
    s2_start, s2_end = _get_slot_times(curr_slot)
    t1_end = _parse_hhmm(s1_end)
    t2_start = _parse_hhmm(s2_start)

    if p1 is not None and p2 is not None:
        if p2 != p1 + 1:
            return False
        if t1_end is not None and t2_start is not None and t2_start < t1_end:
            return False
        return True

    if t1_end is not None and t2_start is not None:
        if t1_end == t2_start:
            return True
        return False

    id1 = _get_slot_id(prev_slot)
    id2 = _get_slot_id(curr_slot)
    if "_" in id1 and "_" in id2:
        prefix1, num1 = id1.rsplit("_", 1)
        prefix2, num2 = id2.rsplit("_", 1)
        if prefix1 == prefix2 and num1.isdigit() and num2.isdigit():
            return int(num2) == int(num1) + 1

    return False


def _resolve_spanned_slots(
    task: Any,
    slot: Any,
    data: Optional[Dict[str, Any]] = None,
) -> List[Any]:
    """
    Resolves the full sequence of time slot objects spanned by `task` when starting at
    (or given) `slot`. Does not mutate `task`, `slot`, or `data`.
    """
    if slot is None:
        return []

    # Case 1: Caller passed a sequence of slots directly as `slot`
    if isinstance(slot, (list, tuple)):
        slots_map, _, _, _ = _build_lookup_maps(data)
        resolved = []
        for s in slot:
            if isinstance(s, str) and s in slots_map:
                resolved.append(slots_map[s])
            else:
                resolved.append(s)
        return resolved

    # Case 2: Task carries `consecutive_slots` (populated by Student 1's `scheduler.py`)
    consec = _get_val(task, "consecutive_slots", "spanned_slots", default=None)
    if isinstance(consec, (list, tuple)) and len(consec) > 0:
        target_id = _get_slot_id(slot)
        consec_ids = {_get_slot_id(s) for s in consec}
        if target_id in consec_ids:
            return list(consec)

    duration = _get_duration(task)
    slots_map, _, _, _ = _build_lookup_maps(data)
    start_slot_obj = slots_map.get(_get_slot_id(slot), slot) if isinstance(slot, str) else slot

    if duration <= 1:
        return [start_slot_obj]

    # Case 3: Multi-slot task (`duration > 1`) where `slot` is the starting slot and
    # `data` provides the schedule's slot catalog.
    if slots_map:
        start_id = _get_slot_id(start_slot_obj)
        if start_id in slots_map:
            start_slot_obj = slots_map[start_id]
        start_day = _get_slot_day(start_slot_obj)
        same_day_slots = [
            s for s in slots_map.values()
            if _get_slot_day(s).lower() == start_day.lower()
        ]

        def _slot_sort_key(s: Any) -> Tuple[int, int, str]:
            p = _get_slot_period(s)
            st, _ = _get_slot_times(s)
            mins = _parse_hhmm(st)
            sid = _get_slot_id(s)
            if p is None and "_" in sid and sid.rsplit("_", 1)[1].isdigit():
                p = int(sid.rsplit("_", 1)[1])
            return (
                p if p is not None else 9999,
                mins if mins is not None else 9999,
                sid,
            )

        same_day_slots.sort(key=_slot_sort_key)
        start_idx = next(
            (i for i, s in enumerate(same_day_slots) if _get_slot_id(s) == start_id),
            None,
        )
        if start_idx is not None and start_idx + duration <= len(same_day_slots):
            return same_day_slots[start_idx : start_idx + duration]

    return [start_slot_obj]


# ============================================================================
# B. Faculty Availability & Conflict Checking
# ============================================================================

def check_faculty_availability(
    task: Any,
    slot: Any,
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Verifies that the assigned faculty member:
    1. Exists in the supplied `data` (if `data` contains a `"faculty"` catalog).
    2. Is available during every period spanned by the proposed assignment.
    3. Is not already assigned to another overlapping class in `timetable`.

    Does not mutate `task`, `slot`, `timetable`, or `data`.
    """
    if task is None or slot is None or timetable is None:
        return False

    faculty_id = _get_faculty_id(task)
    if not faculty_id:
        return False

    duration = _get_duration(task)
    if duration < 1:
        return False

    spanned_slots = _resolve_spanned_slots(task, slot, data)
    if len(spanned_slots) != duration:
        return False

    spanned_ids = [_get_slot_id(s) for s in spanned_slots]
    if any(not sid for sid in spanned_ids):
        return False

    slots_map, _, faculty_map, _ = _build_lookup_maps(data)

    if slots_map:
        if any(sid not in slots_map for sid in spanned_ids):
            return False

    if faculty_map:
        if faculty_id not in faculty_map:
            return False
        fac_record = faculty_map[faculty_id]
        fac_avail = _get_val(fac_record, "available_slots", "available_slot_ids", default=None)
        if fac_avail is not None:
            avail_set = {str(s).strip() for s in fac_avail}
            if not all(sid in avail_set for sid in spanned_ids):
                return False

    task_fac_avail = _get_val(task, "faculty_available_slot_ids", "faculty_available_slots", default=None)
    if task_fac_avail is not None:
        avail_set = {str(s).strip() for s in task_fac_avail}
        if not all(sid in avail_set for sid in spanned_ids):
            return False

    spanned_set = set(spanned_ids)
    for existing in timetable:
        ex_fac_id = _get_faculty_id(existing)
        if ex_fac_id != faculty_id:
            continue
        ex_slots = _extract_existing_slot_ids(existing)
        if spanned_set.intersection(ex_slots):
            return False

    return True


# ============================================================================
# C. Classroom & Laboratory Availability, Capacity, and Conflict Checking
# ============================================================================

def check_room_availability(
    task: Any,
    slot: Any,
    room: Any,
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Verifies that:
    1. The room exists in `data` (if `data` contains a `"rooms"` catalog).
    2. The room is available during every required period.
    3. No other class in `timetable` occupies the same room at an overlapping time.
    4. The room type satisfies the task's required room type.
    5. The room has sufficient seating capacity (`room.capacity >= task.required_capacity`).
    6. The room meets all required equipment/laboratory resource specifications.

    Does not mutate `task`, `slot`, `room`, `timetable`, or `data`.
    """
    if task is None or slot is None or room is None or timetable is None:
        return False

    room_id = _get_room_id(room)
    if not room_id:
        return False

    duration = _get_duration(task)
    if duration < 1:
        return False

    spanned_slots = _resolve_spanned_slots(task, slot, data)
    if len(spanned_slots) != duration:
        return False

    spanned_ids = [_get_slot_id(s) for s in spanned_slots]
    if any(not sid for sid in spanned_ids):
        return False

    slots_map, rooms_map, _, _ = _build_lookup_maps(data)

    room_obj = room
    if rooms_map:
        if room_id not in rooms_map:
            return False
        if isinstance(room, str):
            room_obj = rooms_map[room_id]

    if slots_map:
        if any(sid not in slots_map for sid in spanned_ids):
            return False

    allowed_rooms = _get_val(task, "allowed_room_ids", "allowed_rooms", default=None)
    if allowed_rooms is not None:
        if room_id not in {str(r).strip() for r in allowed_rooms}:
            return False

    req_type = _normalize_room_type_label(_get_required_room_type(task))
    actual_type = _normalize_room_type_label(_get_room_type(room_obj))
    if req_type and actual_type and req_type != actual_type:
        return False

    req_cap = _get_required_capacity(task)
    actual_cap = _get_room_capacity(room_obj)
    if actual_cap <= 0 or actual_cap < req_cap:
        return False

    req_res = _get_required_resources(task)
    if req_res:
        actual_res = _get_room_resources(room_obj)
        if not req_res.issubset(actual_res):
            return False

    room_avail = _get_val(room_obj, "available_slots", "available_slot_ids", default=None)
    if room_avail is None and rooms_map and room_id in rooms_map:
        room_avail = _get_val(rooms_map[room_id], "available_slots", "available_slot_ids", default=None)
    if room_avail is not None:
        avail_set = {str(s).strip() for s in room_avail}
        if not all(sid in avail_set for sid in spanned_ids):
            return False

    spanned_set = set(spanned_ids)
    for existing in timetable:
        ex_room_id = _get_room_id(_get_val(existing, "room_id", "room", default=""))
        if ex_room_id != room_id:
            continue
        ex_slots = _extract_existing_slot_ids(existing)
        if spanned_set.intersection(ex_slots):
            return False

    return True


# ============================================================================
# D. Student-Group Conflict Detection
# ============================================================================

def check_group_conflict(
    task: Any,
    slot: Any,
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Prevents the same student group from attending two overlapping classes.
    Returns `True` if there is NO student-group conflict (assignment is valid for the group),
    or `False` if the group is already scheduled in any spanned period.
    """
    if task is None or slot is None or timetable is None:
        return False

    group_id = _get_group_id(task)
    if not group_id:
        return False

    duration = _get_duration(task)
    if duration < 1:
        return False

    spanned_slots = _resolve_spanned_slots(task, slot, data)
    if len(spanned_slots) != duration:
        return False

    spanned_ids = [_get_slot_id(s) for s in spanned_slots]
    if any(not sid for sid in spanned_ids):
        return False

    spanned_set = set(spanned_ids)
    for existing in timetable:
        ex_group_id = _get_group_id(existing)
        if ex_group_id != group_id:
            continue
        ex_slots = _extract_existing_slot_ids(existing)
        if spanned_set.intersection(ex_slots):
            return False

    return True


# ============================================================================
# E. Laboratory Scheduling Rules & Multi-Slot Consecutiveness Validation
# ============================================================================

def check_lab_constraints(
    task: Any,
    slot: Any,
    room: Any,
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Validates laboratory and multi-period session rules:
    1. A laboratory task (`room_type == 'lab'` or `is_lab == True`) must be placed in
       a laboratory room (`room.type == 'lab'`).
    2. It must occupy the exact required number of consecutive time slots (`duration`).
    3. All occupied slots must fall on the same working day and be strictly consecutive
       according to explicit period numbers (`period[i] == period[i-1] + 1`) or contiguous
       start/end timestamps (`start[i] == end[i-1]`).
    4. Every occupied slot must be within permitted working slots, available for the
       faculty member and room, and free of faculty, room, and student-group clashes.
    """
    if task is None or slot is None or room is None or timetable is None:
        return False

    duration = _get_duration(task)
    if duration < 1:
        return False

    req_type = _normalize_room_type_label(_get_required_room_type(task))
    slots_map, rooms_map, _, _ = _build_lookup_maps(data)

    room_id = _get_room_id(room)
    room_obj = rooms_map.get(room_id, room) if isinstance(room, str) and rooms_map else room
    actual_room_type = _normalize_room_type_label(_get_room_type(room_obj))

    if req_type == "lab" and actual_room_type != "lab":
        return False

    spanned_slots = _resolve_spanned_slots(task, slot, data)
    if len(spanned_slots) != duration:
        return False

    resolved_objs: List[Any] = []
    for s in spanned_slots:
        sid = _get_slot_id(s)
        if not sid:
            return False
        if slots_map:
            if sid not in slots_map:
                return False
            if isinstance(s, str):
                s = slots_map[sid]
        resolved_objs.append(s)

    seen_sids: Set[str] = set()
    for idx, s_obj in enumerate(resolved_objs):
        sid = _get_slot_id(s_obj)
        if sid in seen_sids:
            return False
        seen_sids.add(sid)

        st, et = _get_slot_times(s_obj)
        if st is not None or et is not None:
            t_start = _parse_hhmm(st)
            t_end = _parse_hhmm(et)
            if t_start is None or t_end is None or t_end <= t_start:
                return False

        if idx > 0:
            if not _are_two_slots_consecutive(resolved_objs[idx - 1], s_obj):
                return False

    if not check_faculty_availability(task, resolved_objs, timetable, data):
        return False
    if not check_room_availability(task, resolved_objs, room_obj, timetable, data):
        return False
    if not check_group_conflict(task, resolved_objs, timetable, data):
        return False

    return True


# ============================================================================
# A. Master Assignment Validator (`is_valid_assignment`)
# ============================================================================

def is_valid_assignment(
    task: Any,
    slot: Any,
    room: Any,
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Master constraint-checking function called by Student 1's `scheduler.py`
    (with 4 arguments `task, slot, room, timetable` or 5 arguments including `data`)
    and by Student 2/3 validation workflows.

    Never mutates `timetable`, `task`, `slot`, `room`, or `data`.
    """
    if task is None or slot is None or room is None or timetable is None:
        return False

    task_id = _get_task_id(task)
    subject_id = _get_subject_id(task)
    faculty_id = _get_faculty_id(task)
    group_id = _get_group_id(task)
    duration = _get_duration(task)

    if not subject_id or not faculty_id or not group_id or duration < 1:
        return False

    if task_id:
        for existing in timetable:
            ex_id = _get_task_id(existing)
            if ex_id and ex_id == task_id:
                return False

    spanned_slots = _resolve_spanned_slots(task, slot, data)
    if len(spanned_slots) != duration:
        return False

    slots_map, _, _, _ = _build_lookup_maps(data)

    allowed_days = _get_val(task, "allowed_days", default=None)
    allowed_days_set = {str(d).strip().lower() for d in allowed_days} if allowed_days is not None else None

    resolved_slots: List[Any] = []
    for s in spanned_slots:
        sid = _get_slot_id(s)
        if not sid:
            return False
        s_obj = slots_map[sid] if (slots_map and sid in slots_map and isinstance(s, str)) else s
        if slots_map and sid not in slots_map:
            return False

        s_day = _get_slot_day(s_obj)
        if allowed_days_set is not None and s_day.lower() not in allowed_days_set:
            return False

        st, et = _get_slot_times(s_obj)
        if st is not None or et is not None:
            t_start = _parse_hhmm(st)
            t_end = _parse_hhmm(et)
            if t_start is None or t_end is None or t_end <= t_start:
                return False

        resolved_slots.append(s_obj)

    if not check_faculty_availability(task, resolved_slots, timetable, data):
        return False

    if not check_room_availability(task, resolved_slots, room, timetable, data):
        return False

    if not check_group_conflict(task, resolved_slots, timetable, data):
        return False

    req_room_type = _normalize_room_type_label(_get_required_room_type(task))
    if req_room_type == "lab" or duration > 1:
        if not check_lab_constraints(task, resolved_slots, room, timetable, data):
            return False

    return True


# ============================================================================
# Section 7: Subject-Wise Weekly Lecture Allocation Validation
# ============================================================================

def check_subject_session_allocation(
    timetable: Sequence[Any],
    subjects_or_data: Union[Dict[str, Any], Sequence[Any]],
) -> List[ValidationIssue]:
    """
    Validates that the completed timetable satisfies every subject's weekly
    session count and per-session duration requirements.
    """
    issues: List[ValidationIssue] = []

    if isinstance(subjects_or_data, dict):
        subjects_list = subjects_or_data.get("subjects") or []
    else:
        subjects_list = list(subjects_or_data or [])

    if not subjects_list:
        return issues

    requirements: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for sub in subjects_list:
        sub_id = str(_get_val(sub, "id", "subject_id", default="")).strip()
        grp_id = str(_get_val(sub, "group_id", "student_group", default="")).strip()
        req_sessions = int(_get_val(sub, "weekly_sessions", "required_sessions", "weekly_lectures", default=1))
        req_duration = int(_get_val(sub, "duration", default=1))
        room_type = _normalize_room_type_label(_get_required_room_type(sub))
        if sub_id:
            requirements[(sub_id, grp_id)] = {
                "subject_id": sub_id,
                "name": str(_get_val(sub, "name", "subject_name", default=sub_id)),
                "group_id": grp_id,
                "weekly_sessions": req_sessions,
                "duration": req_duration,
                "room_type": room_type,
            }

    session_counts: Dict[Tuple[str, str], int] = {k: 0 for k in requirements}
    for entry in timetable:
        sub_id = _get_subject_id(entry)
        grp_id = _get_group_id(entry)
        spanned_ids = _extract_existing_slot_ids(entry)
        actual_duration = _get_val(entry, "duration", default=len(spanned_ids) or 1)

        matched_key = None
        if (sub_id, grp_id) in requirements:
            matched_key = (sub_id, grp_id)
        else:
            for (req_sub, req_grp) in requirements:
                if req_sub == sub_id and (not req_grp or not grp_id):
                    matched_key = (req_sub, req_grp)
                    break

        if matched_key is not None:
            session_counts[matched_key] = session_counts.get(matched_key, 0) + 1
            req_info = requirements[matched_key]
            if actual_duration != req_info["duration"] or (spanned_ids and len(spanned_ids) != req_info["duration"]):
                issues.append(
                    ValidationIssue(
                        code="INVALID_SESSION_DURATION",
                        category="subject_allocation",
                        entity_id=sub_id,
                        message=(
                            f"Subject '{req_info['name']}' ({sub_id}) for group '{req_info['group_id']}' "
                            f"requires duration of {req_info['duration']} period(s) per session, "
                            f"but assignment '{_get_task_id(entry)}' occupies {len(spanned_ids) or actual_duration} period(s)."
                        ),
                    )
                )

    for key, req_info in requirements.items():
        actual_count = session_counts.get(key, 0)
        expected_count = req_info["weekly_sessions"]
        sub_id = req_info["subject_id"]
        grp_label = f" (Group {req_info['group_id']})" if req_info["group_id"] else ""

        if actual_count < expected_count:
            missing = expected_count - actual_count
            issues.append(
                ValidationIssue(
                    code="MISSING_SESSIONS",
                    category="subject_allocation",
                    entity_id=sub_id,
                    message=(
                        f"Subject '{req_info['name']}' ({sub_id}){grp_label} requires "
                        f"{expected_count} weekly session(s), but only {actual_count} appear "
                        f"in the timetable ({missing} missing)."
                    ),
                )
            )
        elif actual_count > expected_count:
            extra = actual_count - expected_count
            issues.append(
                ValidationIssue(
                    code="EXTRA_SESSIONS",
                    category="subject_allocation",
                    entity_id=sub_id,
                    message=(
                        f"Subject '{req_info['name']}' ({sub_id}){grp_label} requires "
                        f"{expected_count} weekly session(s), but {actual_count} appear "
                        f"in the timetable ({extra} extra)."
                    ),
                )
            )

    return issues


# ============================================================================
# F. Complete Timetable Validation (`validate_timetable`)
# ============================================================================

def validate_timetable(
    timetable: Sequence[Any],
    data: Optional[Dict[str, Any]] = None,
    subjects: Optional[Sequence[Any]] = None,
) -> ValidationReport:
    """
    Independently audits an entire proposed timetable and collects all scheduling
    violations without stopping at the first error.
    """
    issues: List[ValidationIssue] = []

    if timetable is None or not isinstance(timetable, (list, tuple)):
        return ValidationReport(
            is_valid=False,
            issues=[
                ValidationIssue(
                    code="INVALID_TIMETABLE_FORMAT",
                    category="schema",
                    message="Timetable must be a list or sequence of scheduled assignments.",
                )
            ],
            summary="Invalid timetable container format.",
        )

    slots_map, rooms_map, faculty_map, subjects_map = _build_lookup_maps(data)

    seen_task_ids: Set[str] = set()
    faculty_slot_usage: Dict[Tuple[str, str], str] = {}
    room_slot_usage: Dict[Tuple[str, str], str] = {}
    group_slot_usage: Dict[Tuple[str, str], str] = {}

    for idx, entry in enumerate(timetable):
        task_id = _get_task_id(entry) or f"ENTRY_{idx + 1}"
        sub_id = _get_subject_id(entry)
        fac_id = _get_faculty_id(entry)
        grp_id = _get_group_id(entry)
        room_ref = _get_val(entry, "room_id", "room", default="")
        room_id = _get_room_id(room_ref)
        spanned_ids = _extract_existing_slot_ids(entry)

        sub_meta = subjects_map.get(sub_id, {})
        expected_duration = _get_val(
            entry, "duration", default=_get_val(sub_meta, "duration", default=len(spanned_ids) or 1)
        )
        req_room_type = _normalize_room_type_label(
            str(
                _get_val(
                    entry,
                    "required_room_type",
                    default=_get_val(sub_meta, "room_type", "required_room_type", default=""),
                )
            )
        )
        req_capacity = _get_val(
            entry,
            "required_capacity",
            default=_get_val(sub_meta, "required_capacity", default=0),
        )
        req_resources = _get_required_resources(entry) or _get_required_resources(sub_meta)

        if task_id in seen_task_ids:
            issues.append(
                ValidationIssue(
                    code="DUPLICATE_SESSION",
                    category="duplicate",
                    entity_id=task_id,
                    message=f"Duplicate session '{task_id}' appears more than once in the timetable.",
                )
            )
        seen_task_ids.add(task_id)

        if faculty_map and fac_id not in faculty_map:
            issues.append(
                ValidationIssue(
                    code="UNKNOWN_FACULTY",
                    category="faculty",
                    entity_id=fac_id,
                    message=f"Assignment '{task_id}' references non-existent faculty '{fac_id}'.",
                )
            )
        else:
            fac_avail = None
            if faculty_map and fac_id in faculty_map:
                fac_avail = _get_val(faculty_map[fac_id], "available_slots", "available_slot_ids", default=None)
            if fac_avail is None:
                fac_avail = _get_val(entry, "faculty_available_slot_ids", default=None)
            if fac_avail is not None:
                avail_set = {str(s).strip() for s in fac_avail}
                for sid in spanned_ids:
                    if sid not in avail_set:
                        issues.append(
                            ValidationIssue(
                                code="FACULTY_UNAVAILABLE",
                                category="faculty",
                                entity_id=fac_id,
                                message=(
                                    f"Faculty '{fac_id}' is not available during slot '{sid}' "
                                    f"(assigned to '{task_id}')."
                                ),
                            )
                        )

        room_obj = rooms_map.get(room_id) if rooms_map else (room_ref if isinstance(room_ref, dict) else None)
        if rooms_map and room_id not in rooms_map:
            issues.append(
                ValidationIssue(
                    code="UNKNOWN_ROOM",
                    category="room",
                    entity_id=room_id,
                    message=f"Assignment '{task_id}' references non-existent room '{room_id}'.",
                )
            )
        elif room_obj is not None:
            actual_room_type = _normalize_room_type_label(
                str(_get_val(room_obj, "room_type", "type", default=_get_val(entry, "room_type", default="classroom")))
            )
            if req_room_type and actual_room_type and req_room_type != actual_room_type:
                issues.append(
                    ValidationIssue(
                        code="INVALID_ROOM_TYPE",
                        category="room",
                        entity_id=room_id,
                        message=(
                            f"Assignment '{task_id}' requires room type '{req_room_type}', "
                            f"but room '{room_id}' is of type '{actual_room_type}'."
                        ),
                    )
                )

            actual_cap = _get_room_capacity(room_obj)
            if req_capacity and actual_cap < int(req_capacity):
                issues.append(
                    ValidationIssue(
                        code="INSUFFICIENT_CAPACITY",
                        category="room",
                        entity_id=room_id,
                        message=(
                            f"Room '{room_id}' has capacity {actual_cap}, which is insufficient "
                            f"for '{task_id}' requiring {req_capacity} seats."
                        ),
                    )
                )

            if req_resources:
                actual_res = _get_room_resources(room_obj)
                if not req_resources.issubset(actual_res):
                    missing_res = sorted(req_resources - actual_res)
                    issues.append(
                        ValidationIssue(
                            code="MISSING_RESOURCES",
                            category="room",
                            entity_id=room_id,
                            message=(
                                f"Room '{room_id}' is missing required resources {missing_res} "
                                f"for assignment '{task_id}'."
                            ),
                        )
                    )

            room_avail = _get_val(room_obj, "available_slots", "available_slot_ids", default=None)
            if room_avail is not None:
                r_avail_set = {str(s).strip() for s in room_avail}
                for sid in spanned_ids:
                    if sid not in r_avail_set:
                        issues.append(
                            ValidationIssue(
                                code="ROOM_UNAVAILABLE",
                                category="room",
                                entity_id=room_id,
                                message=(
                                    f"Room '{room_id}' is not available during slot '{sid}' "
                                    f"(assigned to '{task_id}')."
                                ),
                            )
                        )

        if len(spanned_ids) != int(expected_duration):
            issues.append(
                ValidationIssue(
                    code="INVALID_LAB_DURATION",
                    category="laboratory",
                    entity_id=task_id,
                    message=(
                        f"Assignment '{task_id}' requires {expected_duration} slot(s), "
                        f"but {len(spanned_ids)} slot(s) were assigned."
                    ),
                )
            )

        resolved_slot_objs: List[Any] = []
        for sid in spanned_ids:
            if slots_map:
                if sid not in slots_map:
                    issues.append(
                        ValidationIssue(
                            code="UNKNOWN_SLOT",
                            category="slot",
                            entity_id=sid,
                            message=f"Assignment '{task_id}' references unknown time slot '{sid}'.",
                        )
                    )
                else:
                    resolved_slot_objs.append(slots_map[sid])
            else:
                resolved_slot_objs.append({"id": sid, "day": _get_val(entry, "day", default="Monday")})

        if len(resolved_slot_objs) > 1:
            for s_idx in range(1, len(resolved_slot_objs)):
                if not _are_two_slots_consecutive(resolved_slot_objs[s_idx - 1], resolved_slot_objs[s_idx]):
                    issues.append(
                        ValidationIssue(
                            code="NON_CONSECUTIVE_SLOTS",
                            category="laboratory",
                            entity_id=task_id,
                            message=(
                                f"Multi-slot assignment '{task_id}' occupies non-consecutive slots: "
                                f"{spanned_ids}."
                            ),
                        )
                    )
                    break

        for sid in spanned_ids:
            if fac_id:
                fac_key = (fac_id, sid)
                if fac_key in faculty_slot_usage:
                    prev_task = faculty_slot_usage[fac_key]
                    issues.append(
                        ValidationIssue(
                            code="FACULTY_CONFLICT",
                            category="conflict",
                            entity_id=fac_id,
                            message=(
                                f"Faculty conflict: '{fac_id}' is assigned to both '{prev_task}' "
                                f"and '{task_id}' during slot '{sid}'."
                            ),
                        )
                    )
                else:
                    faculty_slot_usage[fac_key] = task_id

            if room_id:
                room_key = (room_id, sid)
                if room_key in room_slot_usage:
                    prev_task = room_slot_usage[room_key]
                    issues.append(
                        ValidationIssue(
                            code="ROOM_CONFLICT",
                            category="conflict",
                            entity_id=room_id,
                            message=(
                                f"Room conflict: room '{room_id}' is assigned to both '{prev_task}' "
                                f"and '{task_id}' during slot '{sid}'."
                            ),
                        )
                    )
                else:
                    room_slot_usage[room_key] = task_id

            if grp_id:
                grp_key = (grp_id, sid)
                if grp_key in group_slot_usage:
                    prev_task = group_slot_usage[grp_key]
                    issues.append(
                        ValidationIssue(
                            code="GROUP_CONFLICT",
                            category="conflict",
                            entity_id=grp_id,
                            message=(
                                f"Student-group conflict: group '{grp_id}' is scheduled for both "
                                f"'{prev_task}' and '{task_id}' during slot '{sid}'."
                            ),
                        )
                    )
                else:
                    group_slot_usage[grp_key] = task_id

    subject_source = subjects if subjects is not None else (data.get("subjects") if isinstance(data, dict) else None)
    if subject_source:
        issues.extend(check_subject_session_allocation(timetable, subject_source))

    is_valid = len(issues) == 0
    summary = (
        f"Timetable validation passed with 0 issues across {len(timetable)} assignment(s)."
        if is_valid
        else f"Timetable validation failed with {len(issues)} issue(s) detected."
    )
    return ValidationReport(is_valid=is_valid, issues=issues, summary=summary)


# ============================================================================
# G. Pre-Scheduling Input Data Validation (`validate_input_data`)
# ============================================================================

def validate_input_data(raw_data: Any) -> ValidationReport:
    """
    Validates the scheduling dataset before the backtracking scheduler starts.
    Never mutates `raw_data`.
    """
    issues: List[ValidationIssue] = []

    if not isinstance(raw_data, dict):
        return ValidationReport(
            is_valid=False,
            issues=[
                ValidationIssue(
                    code="INVALID_DATA_TYPE",
                    category="schema",
                    message="Input scheduling data must be a dictionary.",
                )
            ],
            summary="Input data is not a dictionary.",
        )

    slots_raw = raw_data.get("slots") if "slots" in raw_data else raw_data.get("time_slots")
    rooms_raw = raw_data.get("rooms")
    faculty_raw = raw_data.get("faculty") if "faculty" in raw_data else raw_data.get("faculties")
    subjects_raw = raw_data.get("subjects")
    tasks_raw = raw_data.get("tasks")
    groups_raw = raw_data.get("groups")

    valid_slot_ids: Set[str] = set()
    slot_objs_by_id: Dict[str, Any] = {}
    if not isinstance(slots_raw, list) or len(slots_raw) == 0:
        issues.append(
            ValidationIssue(
                code="MISSING_SLOTS",
                category="slot",
                message="Input data must contain a non-empty 'slots' list.",
            )
        )
    else:
        seen_day_period: Set[Tuple[str, int]] = set()
        for idx, s in enumerate(slots_raw):
            if not isinstance(s, dict):
                issues.append(
                    ValidationIssue(
                        code="INVALID_SLOT_ENTRY",
                        category="slot",
                        message=f"Time slot at index {idx} must be a dictionary.",
                    )
                )
                continue
            sid = _get_slot_id(s)
            day = _get_slot_day(s)
            if not sid:
                issues.append(
                    ValidationIssue(
                        code="MISSING_SLOT_ID",
                        category="slot",
                        message=f"Time slot at index {idx} is missing a valid 'id' or 'slot_id'.",
                    )
                )
                continue
            if sid in valid_slot_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_SLOT_ID",
                        category="slot",
                        entity_id=sid,
                        message=f"Duplicate time slot ID '{sid}' detected.",
                    )
                )
            valid_slot_ids.add(sid)
            slot_objs_by_id[sid] = s

            if not day:
                issues.append(
                    ValidationIssue(
                        code="MISSING_SLOT_DAY",
                        category="slot",
                        entity_id=sid,
                        message=f"Time slot '{sid}' is missing a valid 'day' field.",
                    )
                )

            period = s.get("period")
            if period is not None:
                if isinstance(period, bool) or not isinstance(period, int) or period < 1:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_SLOT_PERIOD",
                            category="slot",
                            entity_id=sid,
                            message=f"Time slot '{sid}' has invalid period '{period}'; must be a positive integer.",
                        )
                    )
                elif day:
                    dp_key = (day.lower(), period)
                    if dp_key in seen_day_period:
                        issues.append(
                            ValidationIssue(
                                code="DUPLICATE_DAY_PERIOD",
                                category="slot",
                                entity_id=sid,
                                message=f"Duplicate period {period} on {day} in slot '{sid}'.",
                            )
                        )
                    seen_day_period.add(dp_key)

            start_str, end_str = _get_slot_times(s)
            if start_str is not None or end_str is not None or "start" in s or "end" in s:
                t_start = _parse_hhmm(start_str)
                t_end = _parse_hhmm(end_str)
                if t_start is None or t_end is None:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_SLOT_TIME_FORMAT",
                            category="slot",
                            entity_id=sid,
                            message=(
                                f"Time slot '{sid}' has an invalid time format "
                                f"(start='{start_str}', end='{end_str}'). Expected 'HH:MM' 24-hour format."
                            ),
                        )
                    )
                elif t_end <= t_start:
                    issues.append(
                        ValidationIssue(
                            code="INVALID_SLOT_TIME_ORDER",
                            category="slot",
                            entity_id=sid,
                            message=(
                                f"Time slot '{sid}' has an invalid time range ({start_str} to {end_str}): "
                                f"end time must be strictly after start time."
                            ),
                        )
                    )

    valid_room_ids: Set[str] = set()
    valid_rooms: List[Dict[str, Any]] = []
    if not isinstance(rooms_raw, list) or len(rooms_raw) == 0:
        issues.append(
            ValidationIssue(
                code="MISSING_ROOMS",
                category="room",
                message="Input data must contain a non-empty 'rooms' list.",
            )
        )
    else:
        for idx, r in enumerate(rooms_raw):
            if not isinstance(r, dict):
                issues.append(
                    ValidationIssue(
                        code="INVALID_ROOM_ENTRY",
                        category="room",
                        message=f"Room at index {idx} must be a dictionary.",
                    )
                )
                continue
            rid = _get_room_id(r)
            if not rid:
                issues.append(
                    ValidationIssue(
                        code="MISSING_ROOM_ID",
                        category="room",
                        message=f"Room at index {idx} is missing required field 'id' or 'room_id'.",
                    )
                )
                continue
            if rid in valid_room_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_ROOM_ID",
                        category="room",
                        entity_id=rid,
                        message=f"Duplicate room ID '{rid}' detected.",
                    )
                )
            valid_room_ids.add(rid)

            cap = r.get("capacity")
            if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
                issues.append(
                    ValidationIssue(
                        code="INVALID_ROOM_CAPACITY",
                        category="room",
                        entity_id=rid,
                        message=f"Room '{rid}' has an invalid capacity ({cap}); must be a positive integer.",
                    )
                )

            r_avail = _get_val(r, "available_slots", "available_slot_ids", default=None)
            if r_avail is not None:
                if not isinstance(r_avail, list) or len(r_avail) == 0:
                    issues.append(
                        ValidationIssue(
                            code="EMPTY_ROOM_AVAILABILITY",
                            category="room",
                            entity_id=rid,
                            message=f"Room '{rid}' has no available time slots.",
                        )
                    )
                elif valid_slot_ids:
                    for sid in r_avail:
                        if str(sid).strip() not in valid_slot_ids:
                            issues.append(
                                ValidationIssue(
                                    code="UNKNOWN_ROOM_AVAILABILITY_SLOT",
                                    category="room",
                                    entity_id=rid,
                                    message=(
                                        f"Room '{rid}' availability references non-existent time slot '{sid}'."
                                    ),
                                )
                            )
            valid_rooms.append(r)

    valid_faculty_ids: Set[str] = set()
    faculty_by_id: Dict[str, Dict[str, Any]] = {}
    if not isinstance(faculty_raw, list) or len(faculty_raw) == 0:
        issues.append(
            ValidationIssue(
                code="MISSING_FACULTY",
                category="faculty",
                message="Input data must contain a non-empty 'faculty' list.",
            )
        )
    else:
        for idx, f in enumerate(faculty_raw):
            if not isinstance(f, dict):
                issues.append(
                    ValidationIssue(
                        code="INVALID_FACULTY_ENTRY",
                        category="faculty",
                        message=f"Faculty entry at index {idx} must be a dictionary.",
                    )
                )
                continue
            fid = str(_get_val(f, "id", "faculty_id", default="")).strip()
            if not fid:
                issues.append(
                    ValidationIssue(
                        code="MISSING_FACULTY_ID",
                        category="faculty",
                        message=f"Faculty entry at index {idx} is missing required field 'id' or 'faculty_id'.",
                    )
                )
                continue
            if fid in valid_faculty_ids:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_FACULTY_ID",
                        category="faculty",
                        entity_id=fid,
                        message=f"Duplicate faculty ID '{fid}' detected.",
                    )
                )
            valid_faculty_ids.add(fid)
            faculty_by_id[fid] = f

            f_avail = _get_val(f, "available_slots", "available_slot_ids", default=None)
            if f_avail is not None:
                if not isinstance(f_avail, list) or len(f_avail) == 0:
                    issues.append(
                        ValidationIssue(
                            code="EMPTY_FACULTY_AVAILABILITY",
                            category="faculty",
                            entity_id=fid,
                            message=f"Faculty '{fid}' has no available time slots.",
                        )
                    )
                elif valid_slot_ids:
                    for sid in f_avail:
                        if str(sid).strip() not in valid_slot_ids:
                            issues.append(
                                ValidationIssue(
                                    code="UNKNOWN_FACULTY_AVAILABILITY_SLOT",
                                    category="faculty",
                                    entity_id=fid,
                                    message=(
                                        f"Faculty '{fid}' availability references non-existent time slot '{sid}'."
                                    ),
                                )
                            )

    valid_group_ids: Set[str] = set()
    group_sizes: Dict[str, int] = {}
    if isinstance(groups_raw, list):
        for idx, g in enumerate(groups_raw):
            if isinstance(g, dict):
                gid = str(_get_val(g, "id", "group_id", default="")).strip()
                if gid:
                    if gid in valid_group_ids:
                        issues.append(
                            ValidationIssue(
                                code="DUPLICATE_GROUP_ID",
                                category="group",
                                entity_id=gid,
                                message=f"Duplicate student group ID '{gid}' detected.",
                            )
                        )
                    valid_group_ids.add(gid)
                    g_size = _get_val(g, "size", "capacity", default=0)
                    if isinstance(g_size, int) and g_size > 0:
                        group_sizes[gid] = g_size

    items_to_check = subjects_raw if isinstance(subjects_raw, list) else (tasks_raw if isinstance(tasks_raw, list) else None)
    if not items_to_check or len(items_to_check) == 0:
        issues.append(
            ValidationIssue(
                code="MISSING_SUBJECTS",
                category="subject",
                message="Input data must contain a non-empty 'subjects' (or 'tasks') list.",
            )
        )
    else:
        seen_sub_keys: Set[Tuple[str, str]] = set()
        for idx, sub in enumerate(items_to_check):
            if not isinstance(sub, dict):
                issues.append(
                    ValidationIssue(
                        code="INVALID_SUBJECT_ENTRY",
                        category="subject",
                        message=f"Subject entry at index {idx} must be a dictionary.",
                    )
                )
                continue

            sub_id = str(_get_val(sub, "id", "subject_id", "task_id", default="")).strip()
            fac_id = _get_faculty_id(sub)
            grp_id = _get_group_id(sub)

            if not sub_id:
                issues.append(
                    ValidationIssue(
                        code="MISSING_SUBJECT_ID",
                        category="subject",
                        message=f"Subject at index {idx} is missing required field 'id' or 'subject_id'.",
                    )
                )
                continue

            if not fac_id:
                issues.append(
                    ValidationIssue(
                        code="MISSING_SUBJECT_FACULTY",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Subject '{sub_id}' is missing required field 'faculty_id'.",
                    )
                )
            elif valid_faculty_ids and fac_id not in valid_faculty_ids:
                issues.append(
                    ValidationIssue(
                        code="NONEXISTENT_FACULTY_REFERENCE",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Faculty {fac_id} referenced by subject {sub_id} does not exist.",
                    )
                )

            if not grp_id:
                issues.append(
                    ValidationIssue(
                        code="MISSING_SUBJECT_GROUP",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Subject '{sub_id}' is missing required field 'group_id' (or 'student_group').",
                    )
                )
            elif valid_group_ids and grp_id not in valid_group_ids:
                issues.append(
                    ValidationIssue(
                        code="NONEXISTENT_GROUP_REFERENCE",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Student group '{grp_id}' referenced by subject '{sub_id}' does not exist.",
                    )
                )

            sub_key = (sub_id, grp_id)
            if "subjects" in raw_data and sub_key in seen_sub_keys:
                issues.append(
                    ValidationIssue(
                        code="DUPLICATE_SUBJECT_ID",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Duplicate subject '{sub_id}' for group '{grp_id}'.",
                    )
                )
            seen_sub_keys.add(sub_key)

            weekly_sessions = _get_val(sub, "weekly_sessions", "required_sessions", "weekly_lectures", default=1)
            if isinstance(weekly_sessions, bool) or not isinstance(weekly_sessions, int) or weekly_sessions < 1:
                issues.append(
                    ValidationIssue(
                        code="INVALID_WEEKLY_SESSIONS",
                        category="subject",
                        entity_id=sub_id,
                        message=(
                            f"Subject {sub_id} requires a positive number of weekly sessions "
                            f"(got {weekly_sessions})."
                        ),
                    )
                )

            duration = _get_val(sub, "duration", default=1)
            if isinstance(duration, bool) or not isinstance(duration, int) or duration < 1:
                issues.append(
                    ValidationIssue(
                        code="INVALID_SUBJECT_DURATION",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Subject '{sub_id}' requires a positive integer duration (got {duration}).",
                    )
                )

            req_cap = _get_val(sub, "required_capacity", default=group_sizes.get(grp_id, 0))
            if isinstance(req_cap, bool) or not isinstance(req_cap, int) or req_cap < 0:
                issues.append(
                    ValidationIssue(
                        code="INVALID_REQUIRED_CAPACITY",
                        category="subject",
                        entity_id=sub_id,
                        message=f"Subject '{sub_id}' has an invalid required_capacity ({req_cap}).",
                    )
                )
                req_cap = 0

            req_type = _normalize_room_type_label(_get_required_room_type(sub))
            req_res = _get_required_resources(sub)

            if valid_rooms and isinstance(duration, int) and duration >= 1:
                matching_type_rooms = [
                    r for r in valid_rooms
                    if _normalize_room_type_label(_get_room_type(r)) == req_type
                ]
                if not matching_type_rooms:
                    issues.append(
                        ValidationIssue(
                            code="NO_MATCHING_ROOM_TYPE",
                            category="room",
                            entity_id=sub_id,
                            message=(
                                f"Subject '{sub_id}' requires a '{req_type}' room, "
                                f"but no room of type '{req_type}' exists."
                            ),
                        )
                    )
                else:
                    cap_rooms = [
                        r for r in matching_type_rooms
                        if _get_room_capacity(r) >= req_cap
                    ]
                    if not cap_rooms:
                        max_cap = max(_get_room_capacity(r) for r in matching_type_rooms)
                        sample_rid = _get_room_id(matching_type_rooms[0])
                        issues.append(
                            ValidationIssue(
                                code="INSUFFICIENT_ROOM_CAPACITY",
                                category="room",
                                entity_id=sub_id,
                                message=(
                                    f"Room {sample_rid} has insufficient capacity (max available: {max_cap}) "
                                    f"for subject {sub_id} requiring {req_cap} seats."
                                ),
                            )
                        )
                    elif req_res:
                        res_rooms = [
                            r for r in cap_rooms
                            if req_res.issubset(_get_room_resources(r))
                        ]
                        if not res_rooms:
                            issues.append(
                                ValidationIssue(
                                    code="NO_ROOM_WITH_RESOURCES",
                                    category="room",
                                    entity_id=sub_id,
                                    message=(
                                        f"No compatible '{req_type}' room has all required resources "
                                        f"{sorted(req_res)} for subject '{sub_id}'."
                                    ),
                                )
                            )

                if duration > 1 and slot_objs_by_id and fac_id in faculty_by_id:
                    has_consec = False
                    for start_sid in slot_objs_by_id:
                        spanned = _resolve_spanned_slots(
                            {"duration": duration}, start_sid, {"slots": list(slot_objs_by_id.values())}
                        )
                        if len(spanned) == duration and all(
                            _are_two_slots_consecutive(spanned[i - 1], spanned[i])
                            for i in range(1, len(spanned))
                        ):
                            fac_avail = _get_val(faculty_by_id[fac_id], "available_slots", "available_slot_ids", default=None)
                            spanned_ids = [_get_slot_id(s) for s in spanned]
                            if fac_avail is None or all(sid in set(fac_avail) for sid in spanned_ids):
                                has_consec = True
                                break
                    if not has_consec:
                        issues.append(
                            ValidationIssue(
                                code="NO_CONSECUTIVE_LAB_SLOTS",
                                category="laboratory",
                                entity_id=sub_id,
                                message=(
                                    f"The laboratory session '{sub_id}' requires {duration} consecutive "
                                    f"available periods for faculty '{fac_id}', but none exist."
                                ),
                            )
                        )

    is_valid = len(issues) == 0
    summary = (
        "Input data validation succeeded with 0 errors."
        if is_valid
        else f"Input data validation failed with {len(issues)} error(s)."
    )
    return ValidationReport(is_valid=is_valid, issues=issues, summary=summary)