"""
bbn.py — Bayesian Belief Network (BBN) for Soft-Constraint Slot Ranking
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Purpose:
While the Constraint Satisfaction Problem (CSP) backtracking engine in `scheduler.py`
and `constraints.py` enforces all HARD constraints (zero clashes, room capacity,
faculty availability, consecutive lab periods), this module implements a pure-Python
Bayesian Belief Network (BBN) to evaluate SOFT preferences and rank valid candidate
time slots from most desirable to least desirable during backtracking search.

IMPORTANT NOTE ON PROBABILITIES:
All Conditional Probability Tables (CPTs) in this module are our own heuristic
domain assumptions based on academic scheduling intuition (e.g., morning lectures
and lighter daily workloads are more comfortable than heavy afternoon schedules).
They are NOT learned or statistically estimated from historical data.

Network Architecture (Directed Acyclic Graph):
  Evidence Nodes (Observed from candidate slot, task, and current partial timetable):
    - TimeOfDay   in {"morning", "midday", "afternoon"}
        * morning:   periods 1-2
        * midday:    period 3
        * afternoon: periods 4+
    - SessionType in {"lecture", "lab"}
    - GroupLoad   in {"light", "medium", "heavy"}
        (periods the student group already has scheduled that day)
        * light:  0-1 periods
        * medium: 2 periods
        * heavy:  3+ periods
    - FacultyLoad in {"light", "medium", "heavy"}
        (periods the faculty member already has scheduled that day)
        * light:  0-1 periods
        * medium: 2 periods
        * heavy:  3+ periods

  Hidden Nodes (Latent comfort factors marginalized out during inference):
    - StudentComfort in {"high", "low"} -> depends on (TimeOfDay, SessionType, GroupLoad)
    - FacultyComfort in {"high", "low"} -> depends on (FacultyLoad)

  Output Node:
    - SlotQuality    in {"good", "poor"} -> depends on (StudentComfort, FacultyComfort)

Exact Inference Formula:
  P(SlotQuality = "good" | TimeOfDay=t, SessionType=s, GroupLoad=g, FacultyLoad=f)
    = sum_{sc in {high, low}} sum_{fc in {high, low}}
        P(SlotQuality = "good" | StudentComfort=sc, FacultyComfort=fc)
        * P(StudentComfort = sc | TimeOfDay=t, SessionType=s, GroupLoad=g)
        * P(FacultyComfort = fc | FacultyLoad=f)

Multi-period Laboratory Sessions:
  For multi-period sessions (e.g., 2-period labs), P(SlotQuality = "good" | evidence)
  is computed for each occupied period and averaged across all occupied periods.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


# ============================================================================
# Node States & Network Structure Metadata
# ============================================================================

TIME_OF_DAY_STATES: Tuple[str, ...] = ("morning", "midday", "afternoon")
SESSION_TYPE_STATES: Tuple[str, ...] = ("lecture", "lab")
LOAD_STATES: Tuple[str, ...] = ("light", "medium", "heavy")
COMFORT_STATES: Tuple[str, ...] = ("high", "low")
SLOT_QUALITY_STATES: Tuple[str, ...] = ("good", "poor")

BBN_STRUCTURE: Dict[str, Dict[str, Any]] = {
    "TimeOfDay": {
        "role": "evidence",
        "states": list(TIME_OF_DAY_STATES),
        "parents": [],
        "description": "Period bucket within the day: morning (1-2), midday (3), afternoon (4+).",
    },
    "SessionType": {
        "role": "evidence",
        "states": list(SESSION_TYPE_STATES),
        "parents": [],
        "description": "Type of academic session: classroom lecture or practical lab.",
    },
    "GroupLoad": {
        "role": "evidence",
        "states": list(LOAD_STATES),
        "parents": [],
        "description": "Periods the student group already has scheduled that day: light (0-1), medium (2), heavy (3+).",
    },
    "FacultyLoad": {
        "role": "evidence",
        "states": list(LOAD_STATES),
        "parents": [],
        "description": "Periods the faculty member already has scheduled that day: light (0-1), medium (2), heavy (3+).",
    },
    "StudentComfort": {
        "role": "hidden",
        "states": list(COMFORT_STATES),
        "parents": ["TimeOfDay", "SessionType", "GroupLoad"],
        "description": "Latent student attentiveness and comfort given time, session type, and daily class load.",
    },
    "FacultyComfort": {
        "role": "hidden",
        "states": list(COMFORT_STATES),
        "parents": ["FacultyLoad"],
        "description": "Latent instructor teaching comfort given their existing daily teaching workload.",
    },
    "SlotQuality": {
        "role": "output",
        "states": list(SLOT_QUALITY_STATES),
        "parents": ["StudentComfort", "FacultyComfort"],
        "description": "Overall suitability of the candidate slot combining student and faculty comfort.",
    },
}

BBN_EDGES: List[Tuple[str, str]] = [
    ("TimeOfDay", "StudentComfort"),
    ("SessionType", "StudentComfort"),
    ("GroupLoad", "StudentComfort"),
    ("FacultyLoad", "FacultyComfort"),
    ("StudentComfort", "SlotQuality"),
    ("FacultyComfort", "SlotQuality"),
]


# ============================================================================
# Conditional Probability Tables (CPTs)
# NOTE: These probabilities are our own assumptions for academic timetable
# preferences and are NOT learned from historical data.
# ============================================================================

# P(StudentComfort | TimeOfDay, SessionType, GroupLoad)
# Key: (TimeOfDay, SessionType, GroupLoad) -> {"high": float, "low": float}
STUDENT_COMFORT_CPT: Dict[Tuple[str, str, str], Dict[str, float]] = {
    # Morning lectures: highest alertness when group load is light
    ("morning", "lecture", "light"):     {"high": 0.92, "low": 0.08},
    ("morning", "lecture", "medium"):    {"high": 0.76, "low": 0.24},
    ("morning", "lecture", "heavy"):     {"high": 0.50, "low": 0.50},
    # Morning labs: strong hands-on focus
    ("morning", "lab", "light"):         {"high": 0.86, "low": 0.14},
    ("morning", "lab", "medium"):        {"high": 0.72, "low": 0.28},
    ("morning", "lab", "heavy"):         {"high": 0.46, "low": 0.54},

    # Midday lectures: good focus, slightly below early morning
    ("midday", "lecture", "light"):      {"high": 0.80, "low": 0.20},
    ("midday", "lecture", "medium"):     {"high": 0.64, "low": 0.36},
    ("midday", "lecture", "heavy"):      {"high": 0.38, "low": 0.62},
    # Midday labs: practical work remains comfortable around midday
    ("midday", "lab", "light"):          {"high": 0.82, "low": 0.18},
    ("midday", "lab", "medium"):         {"high": 0.68, "low": 0.32},
    ("midday", "lab", "heavy"):          {"high": 0.42, "low": 0.58},

    # Afternoon lectures: post-lunch fatigue lowers lecture comfort, especially under heavy load
    ("afternoon", "lecture", "light"):   {"high": 0.58, "low": 0.42},
    ("afternoon", "lecture", "medium"):  {"high": 0.40, "low": 0.60},
    ("afternoon", "lecture", "heavy"):   {"high": 0.18, "low": 0.82},
    # Afternoon labs: interactive lab work holds attention better than afternoon theory lectures
    ("afternoon", "lab", "light"):       {"high": 0.74, "low": 0.26},
    ("afternoon", "lab", "medium"):      {"high": 0.58, "low": 0.42},
    ("afternoon", "lab", "heavy"):       {"high": 0.34, "low": 0.66},
}

# P(FacultyComfort | FacultyLoad)
# Key: FacultyLoad -> {"high": float, "low": float}
# Our own assumption (not learned from data): faculty comfort decreases as same-day periods rise.
FACULTY_COMFORT_CPT: Dict[str, Dict[str, float]] = {
    "light":  {"high": 0.90, "low": 0.10},
    "medium": {"high": 0.68, "low": 0.32},
    "heavy":  {"high": 0.32, "low": 0.68},
}

# P(SlotQuality | StudentComfort, FacultyComfort)
# Key: (StudentComfort, FacultyComfort) -> {"good": float, "poor": float}
# Our own assumption (not learned from data): a slot is best when both students and faculty are comfortable.
SLOT_QUALITY_CPT: Dict[Tuple[str, str], Dict[str, float]] = {
    ("high", "high"): {"good": 0.95, "poor": 0.05},
    ("high", "low"):  {"good": 0.60, "poor": 0.40},
    ("low", "high"):  {"good": 0.55, "poor": 0.45},
    ("low", "low"):   {"good": 0.10, "poor": 0.90},
}


# ============================================================================
# Evidence Discretization Helpers
# ============================================================================

def _extract_attr(obj: Any, *keys: str, default: Any = None) -> Any:
    """Safely reads the first available key or attribute from a dict or dataclass."""
    if obj is None:
        return default
    for k in keys:
        if isinstance(obj, dict) and k in obj and obj[k] is not None:
            return obj[k]
        if hasattr(obj, k) and getattr(obj, k) is not None:
            return getattr(obj, k)
    return default


def classify_time_of_day(period: int) -> str:
    """
    Maps a 1-based integer period index into a TimeOfDay evidence state:
      - periods 1-2 -> 'morning'
      - period 3    -> 'midday'
      - periods 4+  -> 'afternoon'
    """
    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError(f"Period must be a positive integer >= 1, got {period!r}.")
    if period <= 2:
        return "morning"
    if period == 3:
        return "midday"
    return "afternoon"


def classify_session_type(task_or_type: Any, duration: Optional[int] = None) -> str:
    """
    Maps a task object/dict or room-type string into a SessionType evidence state:
      - 'lab'     if room_type is lab/laboratory or duration > 1
      - 'lecture' otherwise
    """
    if isinstance(task_or_type, str):
        label = task_or_type.strip().lower()
        if label in ("lab", "laboratory", "computer_lab", "science_lab"):
            return "lab"
        if label in ("lecture", "classroom"):
            return "lecture" if (duration is None or duration <= 1) else "lab"
        raise ValueError(f"Unrecognized session/room type string: {task_or_type!r}.")

    room_type = str(
        _extract_attr(task_or_type, "room_type", "required_room_type", "type", default="classroom")
    ).strip().lower()
    is_lab_flag = bool(_extract_attr(task_or_type, "is_lab", default=False))
    dur = duration if duration is not None else int(_extract_attr(task_or_type, "duration", default=1))

    if is_lab_flag or room_type in ("lab", "laboratory", "computer_lab", "science_lab") or dur > 1:
        return "lab"
    return "lecture"


def classify_load(periods_already_scheduled: int) -> str:
    """
    Maps the count of periods already scheduled on the same day into a load bucket:
      - 0-1 -> 'light'
      - 2   -> 'medium'
      - 3+  -> 'heavy'
    """
    if isinstance(periods_already_scheduled, bool) or not isinstance(periods_already_scheduled, int) or periods_already_scheduled < 0:
        raise ValueError(
            f"Daily period count must be a non-negative integer, got {periods_already_scheduled!r}."
        )
    if periods_already_scheduled <= 1:
        return "light"
    if periods_already_scheduled == 2:
        return "medium"
    return "heavy"


# ============================================================================
# Exact Bayesian Inference (Summing Over Hidden Nodes)
# ============================================================================

def infer_slot_quality_distribution(
    time_of_day: str,
    session_type: str,
    group_load: str,
    faculty_load: str,
) -> Dict[str, float]:
    """
    Computes the exact posterior distribution P(SlotQuality | evidence) by
    marginalizing (summing) over both hidden nodes: StudentComfort and FacultyComfort.
    """
    sc_key = (time_of_day, session_type, group_load)
    if sc_key not in STUDENT_COMFORT_CPT:
        raise ValueError(f"Invalid StudentComfort parent evidence tuple: {sc_key!r}.")
    if faculty_load not in FACULTY_COMFORT_CPT:
        raise ValueError(f"Invalid FacultyLoad state: {faculty_load!r}.")

    p_student = STUDENT_COMFORT_CPT[sc_key]
    p_faculty = FACULTY_COMFORT_CPT[faculty_load]

    p_good = 0.0
    p_poor = 0.0
    for sc_state in COMFORT_STATES:
        for fc_state in COMFORT_STATES:
            joint_hidden_prob = p_student[sc_state] * p_faculty[fc_state]
            sq_dist = SLOT_QUALITY_CPT[(sc_state, fc_state)]
            p_good += sq_dist["good"] * joint_hidden_prob
            p_poor += sq_dist["poor"] * joint_hidden_prob

    return {
        "good": round(p_good, 6),
        "poor": round(p_poor, 6),
    }


def predict_slot_quality(
    time_of_day: str,
    session_type: str,
    group_load: str,
    faculty_load: str,
) -> float:
    """
    Returns P(SlotQuality = 'good' | TimeOfDay, SessionType, GroupLoad, FacultyLoad)
    by summing over the hidden nodes StudentComfort and FacultyComfort.
    """
    return infer_slot_quality_distribution(
        time_of_day=time_of_day,
        session_type=session_type,
        group_load=group_load,
        faculty_load=faculty_load,
    )["good"]


# ============================================================================
# Partial Timetable Context & Slot Scorer for CSP Backtracking
# ============================================================================

def _entry_occupied_periods_count(entry: Any) -> int:
    """Returns how many periods a scheduled assignment occupies."""
    periods = _extract_attr(entry, "periods", default=None)
    if isinstance(periods, (list, tuple)) and len(periods) > 0:
        return len(periods)
    slot_ids = _extract_attr(entry, "slot_ids", default=None)
    if isinstance(slot_ids, (list, tuple)) and len(slot_ids) > 0:
        return len(slot_ids)
    slots_objs = _extract_attr(entry, "slots", "consecutive_slots", default=None)
    if isinstance(slots_objs, (list, tuple)) and len(slots_objs) > 0:
        return len(slots_objs)
    dur = _extract_attr(entry, "duration", default=1)
    return int(dur) if isinstance(dur, int) and dur >= 1 else 1


def _resolve_entry_day(
    entry: Any,
    slot_lookup: Optional[Dict[str, Any]] = None,
) -> str:
    """Extracts the working day string for a scheduled timetable entry."""
    day = str(_extract_attr(entry, "day", default="") or "").strip()
    if day:
        return day
    slots_objs = _extract_attr(entry, "slots", "consecutive_slots", default=None)
    if isinstance(slots_objs, (list, tuple)) and slots_objs:
        return str(_extract_attr(slots_objs[0], "day", default="") or "").strip()
    if slot_lookup:
        slot_ids = _extract_attr(entry, "slot_ids", default=None)
        first_sid = (
            str(slot_ids[0]).strip()
            if isinstance(slot_ids, (list, tuple)) and slot_ids
            else str(_extract_attr(entry, "slot_id", default="") or "").strip()
        )
        if first_sid in slot_lookup:
            return str(_extract_attr(slot_lookup[first_sid], "day", default="") or "").strip()
    return ""


def count_existing_daily_periods(
    day: str,
    student_group: str,
    faculty_id: str,
    timetable: Sequence[Any],
    exclude_task_id: Optional[str] = None,
    slot_lookup: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """
    Counts `(group_periods, faculty_periods)` already scheduled on `day` in `timetable`
    for `student_group` and `faculty_id`, optionally ignoring `exclude_task_id`.
    """
    target_day = day.strip().lower()
    group_periods = 0
    faculty_periods = 0

    for entry in timetable:
        entry_tid = str(_extract_attr(entry, "task_id", "id", default="") or "").strip()
        if exclude_task_id and entry_tid and entry_tid == exclude_task_id:
            continue

        entry_day = _resolve_entry_day(entry, slot_lookup=slot_lookup).lower()
        if not entry_day or entry_day != target_day:
            continue

        span = _entry_occupied_periods_count(entry)
        entry_group = str(_extract_attr(entry, "student_group", "group_id", "group", default="") or "").strip()
        entry_faculty = str(_extract_attr(entry, "faculty_id", "faculty", default="") or "").strip()

        if student_group and entry_group == student_group:
            group_periods += span
        if faculty_id and entry_faculty == faculty_id:
            faculty_periods += span

    return group_periods, faculty_periods


def _resolve_candidate_day_and_periods(
    task: Any,
    slot_or_slots: Any,
    slot_lookup: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[int]]:
    """
    Extracts `(day, occupied_periods)` from a candidate slot, sequence of slots,
    `_CandidatePlacement`, or `ScheduledAssignment`.
    """
    # Case 1: _CandidatePlacement or object with `spanned_slots`
    spanned = _extract_attr(slot_or_slots, "spanned_slots", default=None)
    if isinstance(spanned, (list, tuple)) and spanned:
        day = str(_extract_attr(spanned[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in spanned]
        return day, periods

    # Case 2: Explicit list/tuple of TimeSlot objects or slot dicts
    if isinstance(slot_or_slots, (list, tuple)):
        if not slot_or_slots:
            raise ValueError("Candidate slot sequence cannot be empty.")
        day = str(_extract_attr(slot_or_slots[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in slot_or_slots]
        return day, periods

    # Case 3: Task carries `consecutive_slots` (populated by scheduler.py for multi-period tasks)
    consec = _extract_attr(task, "consecutive_slots", default=None)
    if isinstance(consec, (list, tuple)) and len(consec) > 0:
        day = str(_extract_attr(consec[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in consec]
        return day, periods

    # Case 4: ScheduledAssignment or dict with `periods` list
    explicit_periods = _extract_attr(slot_or_slots, "periods", default=None)
    if isinstance(explicit_periods, (list, tuple)) and len(explicit_periods) > 0:
        day = _resolve_entry_day(slot_or_slots, slot_lookup=slot_lookup)
        return day, [int(p) for p in explicit_periods]

    # Case 5: Single TimeSlot / dict
    day = str(_extract_attr(slot_or_slots, "day", default="") or "").strip()
    period = int(_extract_attr(slot_or_slots, "period", default=1))
    duration = int(_extract_attr(task, "duration", default=1))
    if duration > 1:
        periods = [period + offset for offset in range(duration)]
    else:
        periods = [period]
    return day, periods


def score_slot(
    task: Any,
    slot_or_slots: Any,
    room_or_timetable: Any = None,
    timetable: Optional[Sequence[Any]] = None,
) -> float:
    """
    Slot-scoring callback compatible with `scheduler.generate_timetable(..., slot_scorer=score_slot)`.

    Supports both 4-argument calls `score_slot(task, slot, room, timetable)` (matching
    `scheduler.py`'s validator convention) and 3-argument calls `score_slot(task, slots, timetable)`.

    For single-period sessions, returns P(SlotQuality='good' | evidence).
    For multi-period labs, computes P(SlotQuality='good' | evidence) for each occupied
    period and returns the arithmetic mean over all occupied periods.
    """
    if timetable is None:
        if isinstance(room_or_timetable, (list, tuple)):
            active_timetable: Sequence[Any] = room_or_timetable
        else:
            active_timetable = ()
    else:
        active_timetable = timetable

    task_id = str(_extract_attr(task, "task_id", "id", default="") or "").strip() or None
    student_group = str(_extract_attr(task, "student_group", "group_id", "group", default="") or "").strip()
    faculty_id = str(_extract_attr(task, "faculty_id", "faculty", default="") or "").strip()
    duration = int(_extract_attr(task, "duration", default=1))

    day, occupied_periods = _resolve_candidate_day_and_periods(task, slot_or_slots)
    session_type = classify_session_type(task, duration=max(duration, len(occupied_periods)))

    group_count, faculty_count = count_existing_daily_periods(
        day=day,
        student_group=student_group,
        faculty_id=faculty_id,
        timetable=active_timetable,
        exclude_task_id=task_id,
    )
    group_load = classify_load(group_count)
    faculty_load = classify_load(faculty_count)

    period_scores = [
        predict_slot_quality(
            time_of_day=classify_time_of_day(period),
            session_type=session_type,
            group_load=group_load,
            faculty_load=faculty_load,
        )
        for period in occupied_periods
    ]
    return round(sum(period_scores) / len(period_scores), 6)


def evaluate_timetable_sessions(
    timetable: Sequence[Any],
    slots: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Evaluates the BBN score and evidence states for every session in a completed
    timetable (evaluated sequentially against the partial timetable at the moment each
    session was placed by the solver, matching the exact scores used during search).

    Returns:
        `(per_task_details, average_score)` where `per_task_details` maps `task_id` to
        a dictionary with `bbn_score`, `time_of_day`, `session_type`, `group_load`,
        and `faculty_load`, and `average_score` is the mean BBN score across all sessions.
    """
    if not timetable:
        return {}, 0.0

    slot_lookup: Dict[str, Any] = {}
    for s in (slots or []):
        sid = str(_extract_attr(s, "id", "slot_id", default="") or "").strip()
        if sid:
            slot_lookup[sid] = s

    details_by_task: Dict[str, Dict[str, Any]] = {}
    scores: List[float] = []

    for idx, entry in enumerate(timetable):
        prior_timetable = timetable[:idx]
        task_id = str(_extract_attr(entry, "task_id", "id", default=f"SESSION_{idx + 1}") or "").strip()
        student_group = str(_extract_attr(entry, "student_group", "group_id", "group", default="") or "").strip()
        faculty_id = str(_extract_attr(entry, "faculty_id", "faculty", default="") or "").strip()

        day, occupied_periods = _resolve_candidate_day_and_periods(
            entry, entry, slot_lookup=slot_lookup
        )
        duration = max(int(_extract_attr(entry, "duration", default=1)), len(occupied_periods))
        session_type = classify_session_type(entry, duration=duration)

        group_count, faculty_count = count_existing_daily_periods(
            day=day,
            student_group=student_group,
            faculty_id=faculty_id,
            timetable=prior_timetable,
            exclude_task_id=task_id,
            slot_lookup=slot_lookup,
        )
        group_load = classify_load(group_count)
        faculty_load = classify_load(faculty_count)

        tods = [classify_time_of_day(p) for p in occupied_periods]
        period_scores = [
            predict_slot_quality(
                time_of_day=tod,
                session_type=session_type,
                group_load=group_load,
                faculty_load=faculty_load,
            )
            for tod in tods
        ]
        session_score = round(sum(period_scores) / len(period_scores), 4)
        scores.append(session_score)

        unique_tods = list(dict.fromkeys(tods))
        details_by_task[task_id] = {
            "task_id": task_id,
            "bbn_score": session_score,
            "time_of_day": "/".join(unique_tods),
            "session_type": session_type,
            "group_load": f"{group_load} ({group_count})",
            "faculty_load": f"{faculty_load} ({faculty_count})",
        }

    avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    return details_by_task, avg_score
