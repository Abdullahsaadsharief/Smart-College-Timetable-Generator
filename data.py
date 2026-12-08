"""
data.py — Input Data Loading, Validation, and Preparation Module (Student 2)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Responsibilities implemented in this module:
1. Loading sample scheduling data from `data/sample_data.json` (`load_sample_data`).
2. Loading structured JSON scheduling datasets from any path (`load_data_from_json`).
3. Validating and normalizing raw scheduling datasets (`validate_and_prepare_data`)
   without mutating the caller's original dictionary.
4. Generating normalized scheduling tasks, slots, and rooms with dual-key compatibility
   so both Student 1's `scheduler.py` (`slot_id`, `room_id`, `task_id`, `student_group`,
   `room_type`) and Student 2/Student 3's conventions (`id`, `group_id`, `type`,
   `required_room_type`, `available_slots`) work seamlessly.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from constraints import ValidationReport, validate_input_data

DEFAULT_SAMPLE_DATA_PATH = Path(__file__).resolve().parent / "data" / "sample_data.json"


class DataValidationError(ValueError):
    """
    Exception raised when input data fails schema or consistency validation
    in strict mode. Carries the full `ValidationReport` in `.report`.
    """

    def __init__(self, message: str, report: Optional[ValidationReport] = None) -> None:
        super().__init__(message)
        self.report = report


def load_data_from_json(file_path: str | Path) -> Dict[str, Any]:
    """
    Loads scheduling input data from a JSON file.

    Args:
        file_path: Path to the JSON dataset file.

    Returns:
        Parsed Python dictionary containing the scheduling dataset.

    Raises:
        FileNotFoundError: If `file_path` does not exist.
        ValueError: If the file does not contain valid JSON object data.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Scheduling data file not found: '{path}'")

    try:
        with path.open("r", encoding="utf-8") as fh:
            content = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in '{path}': {exc}") from exc

    if not isinstance(content, dict):
        raise ValueError(f"Expected top-level JSON object in '{path}', got {type(content).__name__}.")

    return content


def load_sample_data() -> Dict[str, Any]:
    """
    Loads the project's default realistic college dataset from `data/sample_data.json`.
    """
    return load_data_from_json(DEFAULT_SAMPLE_DATA_PATH)


def _infer_slot_periods(slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Ensures every normalized slot dictionary has a 1-based integer `period` per day,
    an explicit `id` and `slot_id`, and a formatted `time_range` label (`"09:00-10:00"`).
    """
    normalized_slots: List[Dict[str, Any]] = []
    by_day: Dict[str, List[Dict[str, Any]]] = {}
    day_order: List[str] = []

    for raw_slot in slots:
        s = copy.deepcopy(raw_slot)
        sid = str(s.get("id") or s.get("slot_id") or "").strip()
        day = str(s.get("day") or "").strip()
        s["id"] = sid
        s["slot_id"] = sid
        s["day"] = day

        start = str(s.get("start") or "").strip()
        end = str(s.get("end") or "").strip()
        if start and end and not s.get("time_range"):
            s["time_range"] = f"{start}-{end}"
        elif s.get("time_range") and "-" in str(s["time_range"]) and (not start or not end):
            parts = [p.strip() for p in str(s["time_range"]).split("-", 1)]
            if len(parts) == 2:
                s.setdefault("start", parts[0])
                s.setdefault("end", parts[1])

        if day not in by_day:
            by_day[day] = []
            day_order.append(day)
        by_day[day].append(s)

    for day in day_order:
        day_list = by_day[day]

        # If any slot on this day lacks an integer `period`, sort by start time and assign 1..N
        if any(not isinstance(item.get("period"), int) for item in day_list):
            def _sort_key(item: Dict[str, Any]) -> Tuple[int, str]:
                st = str(item.get("start") or "")
                try:
                    dt = datetime.strptime(st, "%H:%M")
                    return (dt.hour * 60 + dt.minute, item["id"])
                except ValueError:
                    return (9999, item["id"])

            day_list_sorted = sorted(day_list, key=_sort_key)
            for idx, item in enumerate(day_list_sorted, start=1):
                if not isinstance(item.get("period"), int):
                    item["period"] = idx

        normalized_slots.extend(day_list)

    return normalized_slots


def validate_and_prepare_data(
    raw_data: Dict[str, Any],
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """
    Validates `raw_data` using `constraints.validate_input_data()` and prepares
    normalized collections (`slots`, `rooms`, `faculty`, `groups`, `subjects`, `tasks`)
    ready for Student 1's `scheduler.generate_timetable()` and Student 3's `app.py`.

    Never mutates `raw_data`.

    Args:
        raw_data: Raw input dictionary loaded from JSON or UI form.
        raise_on_error: If True, raises `DataValidationError` when validation fails.
                        If False (default), returns the prepared dictionary with
                        `is_valid=False` and `validation_report` populated.

    Returns:
        Dictionary containing:
        - `is_valid` (`bool`): True if all input validations passed.
        - `validation_report` (`ValidationReport`): Full report with `.issues` and `.errors`.
        - `errors` (`List[str]`): List of human-readable validation error strings.
        - `slots` (`List[Dict]`): Normalized time slots.
        - `rooms` (`List[Dict]`): Normalized classrooms and laboratories.
        - `faculty` (`List[Dict]`): Normalized faculty records.
        - `groups` (`List[Dict]`): Normalized student group records.
        - `subjects` (`List[Dict]`): Normalized subject requirement records.
        - `tasks` (`List[Dict]`): Expanded individual scheduling tasks (1 per weekly session).
    """
    copied = copy.deepcopy(raw_data) if isinstance(raw_data, dict) else {}
    report = validate_input_data(copied)

    if not report.is_valid:
        if raise_on_error:
            raise DataValidationError("; ".join(report.errors), report=report)
        return {
            "is_valid": False,
            "validation_report": report,
            "errors": report.errors,
            "slots": [],
            "rooms": [],
            "faculty": [],
            "groups": [],
            "subjects": [],
            "tasks": [],
        }

    # 1. Normalize Slots
    slots = _infer_slot_periods(copied.get("slots") or copied.get("time_slots") or [])
    all_slot_ids = [s["id"] for s in slots]

    # 2. Normalize Faculty
    faculty_list: List[Dict[str, Any]] = []
    faculty_map: Dict[str, Dict[str, Any]] = {}
    for f in copied.get("faculty") or copied.get("faculties") or []:
        fid = str(f.get("id") or f.get("faculty_id") or "").strip()
        fname = str(f.get("name") or f.get("faculty_name") or fid).strip()
        avail = list(f.get("available_slots") or f.get("available_slot_ids") or all_slot_ids)
        norm_fac = {
            **f,
            "id": fid,
            "faculty_id": fid,
            "name": fname,
            "faculty_name": fname,
            "available_slots": avail,
            "available_slot_ids": avail,
        }
        faculty_list.append(norm_fac)
        faculty_map[fid] = norm_fac

    # 3. Normalize Rooms
    rooms_list: List[Dict[str, Any]] = []
    for r in copied.get("rooms") or []:
        rid = str(r.get("id") or r.get("room_id") or "").strip()
        rname = str(r.get("name") or rid).strip()
        rtype = str(r.get("type") or r.get("room_type") or "classroom").strip().lower()
        if rtype in ("laboratory", "computer_lab", "science_lab"):
            rtype = "lab"
        avail = list(r.get("available_slots") or r.get("available_slot_ids") or all_slot_ids)
        resources = [str(res).strip().lower() for res in (r.get("resources") or [])]
        norm_room = {
            **r,
            "id": rid,
            "room_id": rid,
            "name": rname,
            "type": rtype,
            "room_type": rtype,
            "capacity": int(r.get("capacity", 60)),
            "resources": resources,
            "available_slots": avail,
            "available_slot_ids": avail,
        }
        rooms_list.append(norm_room)

    # 4. Normalize Groups
    groups_list: List[Dict[str, Any]] = []
    group_sizes: Dict[str, int] = {}
    for g in copied.get("groups") or []:
        gid = str(g.get("id") or g.get("group_id") or "").strip()
        gname = str(g.get("name") or gid).strip()
        gsize = int(g.get("size") or g.get("capacity") or 0)
        norm_grp = {
            **g,
            "id": gid,
            "group_id": gid,
            "name": gname,
            "size": gsize,
        }
        groups_list.append(norm_grp)
        if gsize > 0:
            group_sizes[gid] = gsize

    # 5. Normalize Subjects & Expand into Individual Session Tasks
    subjects_list: List[Dict[str, Any]] = []
    tasks_list: List[Dict[str, Any]] = []

    raw_subjects = copied.get("subjects") or []
    for sub in raw_subjects:
        sub_id = str(sub.get("id") or sub.get("subject_id") or "").strip()
        sub_name = str(sub.get("name") or sub.get("subject_name") or sub_id).strip()
        fac_id = str(sub.get("faculty_id") or sub.get("faculty") or "").strip()
        fac_info = faculty_map.get(fac_id, {})
        fac_name = str(sub.get("faculty_name") or fac_info.get("name") or fac_id).strip()
        grp_id = str(sub.get("group_id") or sub.get("student_group") or "").strip()
        weekly_sessions = int(sub.get("weekly_sessions") or sub.get("required_sessions") or 1)
        duration = int(sub.get("duration") or 1)
        rtype = str(sub.get("room_type") or sub.get("required_room_type") or "classroom").strip().lower()
        if rtype in ("laboratory", "computer_lab", "science_lab"):
            rtype = "lab"
        req_cap = int(sub.get("required_capacity") or group_sizes.get(grp_id, 0))
        req_res = [str(res).strip().lower() for res in (sub.get("required_resources") or [])]
        fac_avail = list(
            sub.get("faculty_available_slot_ids")
            or fac_info.get("available_slots")
            or all_slot_ids
        )

        norm_sub = {
            **sub,
            "id": sub_id,
            "subject_id": sub_id,
            "name": sub_name,
            "subject_name": sub_name,
            "faculty_id": fac_id,
            "faculty_name": fac_name,
            "group_id": grp_id,
            "student_group": grp_id,
            "weekly_sessions": weekly_sessions,
            "required_sessions": weekly_sessions,
            "duration": duration,
            "room_type": rtype,
            "required_room_type": rtype,
            "required_capacity": req_cap,
            "required_resources": req_res,
            "faculty_available_slot_ids": fac_avail,
        }
        subjects_list.append(norm_sub)

        kind = "LAB" if rtype == "lab" or duration > 1 else "LECTURE"
        for session_num in range(1, weekly_sessions + 1):
            tid = f"{sub_id}_{grp_id}_{kind}_{session_num}"
            tasks_list.append(
                {
                    "id": tid,
                    "task_id": tid,
                    "subject_id": sub_id,
                    "subject_name": sub_name,
                    "faculty_id": fac_id,
                    "faculty_name": fac_name,
                    "group_id": grp_id,
                    "student_group": grp_id,
                    "duration": duration,
                    "room_type": rtype,
                    "required_room_type": rtype,
                    "required_capacity": req_cap,
                    "required_resources": req_res,
                    "faculty_available_slot_ids": fac_avail,
                    "session_number": session_num,
                    "total_sessions": weekly_sessions,
                    "required_sessions": 1,
                }
            )

    return {
        "metadata": copy.deepcopy(copied.get("metadata") or {}),
        "is_valid": True,
        "validation_report": report,
        "errors": [],
        "slots": slots,
        "rooms": rooms_list,
        "faculty": faculty_list,
        "groups": groups_list,
        "subjects": subjects_list,
        "tasks": tasks_list,
    }


def get_sample_tasks() -> List[Dict[str, Any]]:
    """Convenience helper returning expanded scheduling tasks from `sample_data.json`."""
    prepared = validate_and_prepare_data(load_sample_data(), raise_on_error=True)
    return prepared["tasks"]


def get_sample_slots() -> List[Dict[str, Any]]:
    """Convenience helper returning normalized time slots from `sample_data.json`."""
    prepared = validate_and_prepare_data(load_sample_data(), raise_on_error=True)
    return prepared["slots"]


def get_sample_rooms() -> List[Dict[str, Any]]:
    """Convenience helper returning normalized rooms from `sample_data.json`."""
    prepared = validate_and_prepare_data(load_sample_data(), raise_on_error=True)
    return prepared["rooms"]