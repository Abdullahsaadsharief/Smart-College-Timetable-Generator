"""
bbn.py — Bayesian Belief Network (BBN) for Soft-Constraint Slot Ranking
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Purpose:
While the Constraint Satisfaction Problem (CSP) backtracking engine in `scheduler.py`
and `constraints.py` enforces all HARD constraints (zero clashes, room capacity,
faculty availability, consecutive lab periods), this module implements a pure-Python
Bayesian Belief Network (BBN) to evaluate SOFT preferences and rank valid candidate
time slots from most desirable to least desirable during backtracking search.

Supports Three Explicit Scheduling Modes:
  1. `csp_only`  — CSP backtracking without BBN ranking.
  2. `heuristic` — CSP + original manually defined heuristic CPT assumptions.
  3. `trained`   — CSP + data-trained CPTs loaded from `models/trained_bbn.json`
                   (learned from >= 10,000 valid training records via `train_bbn.py`).

NOTE ON ORIGINAL HEURISTIC PROBABILITIES:
`STUDENT_COMFORT_CPT`, `FACULTY_COMFORT_CPT`, and `SLOT_QUALITY_CPT` below preserve
the original heuristic domain assumptions (NOT learned from data) for baseline
comparison and reproducibility. When a validated trained model artifact exists at
`models/trained_bbn.json`, the trained BBN is used as the preferred BBN model.
When `mode="trained"` is explicitly requested and the trained artifact is missing,
corrupt, or trained on fewer than 10,000 valid records, `TrainedBBNLoadError` is
raised — this module NEVER silently substitutes heuristic CPTs while claiming the
model is data-trained.

Network Architecture (Directed Acyclic Graph — 7 Nodes, 6 Edges):
  Evidence Nodes (Observed from candidate slot, task, and current partial timetable):
    - TimeOfDay   in {"morning", "midday", "afternoon"}
        * morning:   periods 1-2
        * midday:    period 3
        * afternoon: periods 4+
    - SessionType in {"lecture", "lab"}
    - GroupLoad   in {"light", "medium", "heavy"}
        (periods the student group already has scheduled that day: 0-1, 2, 3+)
    - FacultyLoad in {"light", "medium", "heavy"}
        (periods the faculty member already has scheduled that day: 0-1, 2, 3+)

  Hidden / Intermediate Nodes (marginalized out during deployment inference):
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

import copy
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union


# ============================================================================
# Mode Constants, Paths & Node States
# ============================================================================

BBN_MODE_CSP_ONLY = "csp_only"
BBN_MODE_HEURISTIC = "heuristic"
BBN_MODE_TRAINED = "trained"
VALID_BBN_MODES: Tuple[str, ...] = (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED)

MIN_REQUIRED_TRAINING_RECORDS = 10_000

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_TRAINED_MODEL_PATH = DEFAULT_MODELS_DIR / "trained_bbn.json"
DEFAULT_TRAINING_METADATA_PATH = DEFAULT_MODELS_DIR / "training_metadata.json"
DEFAULT_EVALUATION_METRICS_PATH = DEFAULT_MODELS_DIR / "evaluation_metrics.json"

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
# Original Heuristic Conditional Probability Tables (Preserved for Baseline)
# NOTE: These probabilities are our own domain assumptions and are NOT learned
# from data. Learned parameters are loaded from `models/trained_bbn.json`.
# ============================================================================

# P(StudentComfort | TimeOfDay, SessionType, GroupLoad) — 18 rows
STUDENT_COMFORT_CPT: Dict[Tuple[str, str, str], Dict[str, float]] = {
    ("morning", "lecture", "light"):     {"high": 0.92, "low": 0.08},
    ("morning", "lecture", "medium"):    {"high": 0.76, "low": 0.24},
    ("morning", "lecture", "heavy"):     {"high": 0.50, "low": 0.50},
    ("morning", "lab", "light"):         {"high": 0.86, "low": 0.14},
    ("morning", "lab", "medium"):        {"high": 0.72, "low": 0.28},
    ("morning", "lab", "heavy"):         {"high": 0.46, "low": 0.54},

    ("midday", "lecture", "light"):      {"high": 0.80, "low": 0.20},
    ("midday", "lecture", "medium"):     {"high": 0.64, "low": 0.36},
    ("midday", "lecture", "heavy"):      {"high": 0.38, "low": 0.62},
    ("midday", "lab", "light"):          {"high": 0.82, "low": 0.18},
    ("midday", "lab", "medium"):         {"high": 0.68, "low": 0.32},
    ("midday", "lab", "heavy"):          {"high": 0.42, "low": 0.58},

    ("afternoon", "lecture", "light"):   {"high": 0.58, "low": 0.42},
    ("afternoon", "lecture", "medium"):  {"high": 0.40, "low": 0.60},
    ("afternoon", "lecture", "heavy"):   {"high": 0.18, "low": 0.82},
    ("afternoon", "lab", "light"):       {"high": 0.74, "low": 0.26},
    ("afternoon", "lab", "medium"):      {"high": 0.58, "low": 0.42},
    ("afternoon", "lab", "heavy"):       {"high": 0.34, "low": 0.66},
}

# P(FacultyComfort | FacultyLoad) — 3 rows
FACULTY_COMFORT_CPT: Dict[str, Dict[str, float]] = {
    "light":  {"high": 0.90, "low": 0.10},
    "medium": {"high": 0.68, "low": 0.32},
    "heavy":  {"high": 0.32, "low": 0.68},
}

# P(SlotQuality | StudentComfort, FacultyComfort) — 4 rows
SLOT_QUALITY_CPT: Dict[Tuple[str, str], Dict[str, float]] = {
    ("high", "high"): {"good": 0.95, "poor": 0.05},
    ("high", "low"):  {"good": 0.60, "poor": 0.40},
    ("low", "high"):  {"good": 0.55, "poor": 0.45},
    ("low", "low"):   {"good": 0.10, "poor": 0.90},
}

# Explicit aliases emphasizing these are the original heuristic baseline tables
HEURISTIC_STUDENT_COMFORT_CPT = STUDENT_COMFORT_CPT
HEURISTIC_FACULTY_COMFORT_CPT = FACULTY_COMFORT_CPT
HEURISTIC_SLOT_QUALITY_CPT = SLOT_QUALITY_CPT


# ============================================================================
# BBN Model Container, Validation & Serialization
# ============================================================================

class TrainedBBNLoadError(RuntimeError):
    """Raised when a trained BBN artifact is missing, malformed, or invalid."""


def validate_cpt_bundle(
    student_comfort_cpt: Dict[Tuple[str, str, str], Dict[str, float]],
    faculty_comfort_cpt: Dict[str, Dict[str, float]],
    slot_quality_cpt: Dict[Tuple[str, str], Dict[str, float]],
    tolerance: float = 1e-4,
) -> None:
    """
    Validates that all 25 CPT rows (18 + 3 + 4) exist, contain valid probabilities
    in [0.0, 1.0], and sum to 1.0 within `tolerance`.
    Raises `ValueError` on any violation.
    """
    expected_sc_keys = {
        (t, s, g)
        for t in TIME_OF_DAY_STATES
        for s in SESSION_TYPE_STATES
        for g in LOAD_STATES
    }
    if set(student_comfort_cpt.keys()) != expected_sc_keys:
        missing = sorted(expected_sc_keys - set(student_comfort_cpt.keys()))
        extra = sorted(set(student_comfort_cpt.keys()) - expected_sc_keys)
        raise ValueError(
            f"StudentComfort CPT must contain all 18 parent combinations "
            f"(missing={missing[:5]}, extra={extra[:5]})."
        )
    for key, dist in student_comfort_cpt.items():
        if not isinstance(dist, dict) or set(dist.keys()) != set(COMFORT_STATES):
            raise ValueError(f"StudentComfort CPT row {key!r} must have states {COMFORT_STATES}.")
        total = 0.0
        for st_name, prob in dist.items():
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob):
                raise ValueError(f"Non-finite probability for StudentComfort[{key}][{st_name}]: {prob!r}.")
            if prob < 0.0 or prob > 1.0:
                raise ValueError(f"Out-of-range probability for StudentComfort[{key}][{st_name}]: {prob}.")
            total += float(prob)
        if abs(total - 1.0) > tolerance:
            raise ValueError(f"StudentComfort[{key}] probabilities sum to {total:.6f}, expected 1.0.")

    expected_fc_keys = set(LOAD_STATES)
    if set(faculty_comfort_cpt.keys()) != expected_fc_keys:
        raise ValueError(
            f"FacultyComfort CPT must contain exactly states {LOAD_STATES}, "
            f"got {sorted(faculty_comfort_cpt.keys())}."
        )
    for key, dist in faculty_comfort_cpt.items():
        if not isinstance(dist, dict) or set(dist.keys()) != set(COMFORT_STATES):
            raise ValueError(f"FacultyComfort CPT row {key!r} must have states {COMFORT_STATES}.")
        total = 0.0
        for st_name, prob in dist.items():
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob):
                raise ValueError(f"Non-finite probability for FacultyComfort[{key}][{st_name}]: {prob!r}.")
            if prob < 0.0 or prob > 1.0:
                raise ValueError(f"Out-of-range probability for FacultyComfort[{key}][{st_name}]: {prob}.")
            total += float(prob)
        if abs(total - 1.0) > tolerance:
            raise ValueError(f"FacultyComfort[{key}] probabilities sum to {total:.6f}, expected 1.0.")

    expected_sq_keys = {(sc, fc) for sc in COMFORT_STATES for fc in COMFORT_STATES}
    if set(slot_quality_cpt.keys()) != expected_sq_keys:
        raise ValueError(
            f"SlotQuality CPT must contain all 4 parent combinations, "
            f"got {sorted(slot_quality_cpt.keys())}."
        )
    for key, dist in slot_quality_cpt.items():
        if not isinstance(dist, dict) or set(dist.keys()) != set(SLOT_QUALITY_STATES):
            raise ValueError(f"SlotQuality CPT row {key!r} must have states {SLOT_QUALITY_STATES}.")
        total = 0.0
        for st_name, prob in dist.items():
            if isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob):
                raise ValueError(f"Non-finite probability for SlotQuality[{key}][{st_name}]: {prob!r}.")
            if prob < 0.0 or prob > 1.0:
                raise ValueError(f"Out-of-range probability for SlotQuality[{key}][{st_name}]: {prob}.")
            total += float(prob)
        if abs(total - 1.0) > tolerance:
            raise ValueError(f"SlotQuality[{key}] probabilities sum to {total:.6f}, expected 1.0.")


@dataclass
class BBNModel:
    """
    Immutable-style container for a 7-node Bayesian Belief Network's CPT tables
    and provenance metadata (`heuristic` or `trained`).
    """
    student_comfort_cpt: Dict[Tuple[str, str, str], Dict[str, float]]
    faculty_comfort_cpt: Dict[str, Dict[str, float]]
    slot_quality_cpt: Dict[Tuple[str, str], Dict[str, float]]
    model_source: str = BBN_MODE_HEURISTIC
    model_version: str = "1.0.0-heuristic"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_cpt_bundle(
            self.student_comfort_cpt,
            self.faculty_comfort_cpt,
            self.slot_quality_cpt,
        )

    @property
    def is_trained(self) -> bool:
        return self.model_source == BBN_MODE_TRAINED

    @property
    def total_cpt_rows(self) -> int:
        return (
            len(self.student_comfort_cpt)
            + len(self.faculty_comfort_cpt)
            + len(self.slot_quality_cpt)
        )

    def to_serializable_dict(self) -> Dict[str, Any]:
        """Serializes CPT dictionaries with stringified pipe-delimited keys for JSON storage."""
        return {
            "schema_version": "1.0",
            "model_source": self.model_source,
            "model_version": self.model_version,
            "network_structure": {
                "nodes": copy.deepcopy(BBN_STRUCTURE),
                "edges": [list(edge) for edge in BBN_EDGES],
                "cpt_row_counts": {
                    "StudentComfort": len(self.student_comfort_cpt),
                    "FacultyComfort": len(self.faculty_comfort_cpt),
                    "SlotQuality": len(self.slot_quality_cpt),
                    "total": self.total_cpt_rows,
                },
            },
            "cpts": {
                "StudentComfort": {
                    f"{t}|{s}|{g}": {"high": float(p["high"]), "low": float(p["low"])}
                    for (t, s, g), p in self.student_comfort_cpt.items()
                },
                "FacultyComfort": {
                    fl: {"high": float(p["high"]), "low": float(p["low"])}
                    for fl, p in self.faculty_comfort_cpt.items()
                },
                "SlotQuality": {
                    f"{sc}|{fc}": {"good": float(p["good"]), "poor": float(p["poor"])}
                    for (sc, fc), p in self.slot_quality_cpt.items()
                },
            },
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_serializable_dict(cls, payload: Dict[str, Any]) -> "BBNModel":
        """Deserializes and strictly validates a saved JSON BBN model payload."""
        if not isinstance(payload, dict):
            raise TrainedBBNLoadError("BBN artifact JSON must be a top-level object.")

        cpts = payload.get("cpts")
        if not isinstance(cpts, dict):
            raise TrainedBBNLoadError("BBN artifact is missing required 'cpts' section.")

        raw_sc = cpts.get("StudentComfort")
        raw_fc = cpts.get("FacultyComfort")
        raw_sq = cpts.get("SlotQuality")
        if not isinstance(raw_sc, dict) or not isinstance(raw_fc, dict) or not isinstance(raw_sq, dict):
            raise TrainedBBNLoadError(
                "BBN artifact 'cpts' must include 'StudentComfort', 'FacultyComfort', and 'SlotQuality'."
            )

        sc_cpt: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        for k, v in raw_sc.items():
            parts = str(k).split("|")
            if len(parts) != 3:
                raise TrainedBBNLoadError(f"Malformed StudentComfort key: {k!r}.")
            sc_cpt[(parts[0], parts[1], parts[2])] = {
                "high": float(v["high"]),
                "low": float(v["low"]),
            }

        fc_cpt: Dict[str, Dict[str, float]] = {}
        for k, v in raw_fc.items():
            fc_cpt[str(k)] = {"high": float(v["high"]), "low": float(v["low"])}

        sq_cpt: Dict[Tuple[str, str], Dict[str, float]] = {}
        for k, v in raw_sq.items():
            parts = str(k).split("|")
            if len(parts) != 2:
                raise TrainedBBNLoadError(f"Malformed SlotQuality key: {k!r}.")
            sq_cpt[(parts[0], parts[1])] = {
                "good": float(v["good"]),
                "poor": float(v["poor"]),
            }

        try:
            validate_cpt_bundle(sc_cpt, fc_cpt, sq_cpt)
        except ValueError as exc:
            raise TrainedBBNLoadError(f"Invalid CPT probabilities in model artifact: {exc}") from exc

        return cls(
            student_comfort_cpt=sc_cpt,
            faculty_comfort_cpt=fc_cpt,
            slot_quality_cpt=sq_cpt,
            model_source=str(payload.get("model_source", BBN_MODE_TRAINED)),
            model_version=str(payload.get("model_version", "unknown")),
            metadata=copy.deepcopy(payload.get("metadata") or {}),
        )


_HEURISTIC_MODEL_SINGLETON: Optional[BBNModel] = None
_TRAINED_MODEL_CACHE: Dict[str, Tuple[int, BBNModel]] = {}


def clear_trained_bbn_cache() -> None:
    """Clears cached trained BBN artifacts (useful for tests and hot-reloading)."""
    _TRAINED_MODEL_CACHE.clear()


def get_heuristic_bbn() -> BBNModel:
    """Returns the preserved original manually defined heuristic BBN model."""
    global _HEURISTIC_MODEL_SINGLETON
    if _HEURISTIC_MODEL_SINGLETON is None:
        _HEURISTIC_MODEL_SINGLETON = BBNModel(
            student_comfort_cpt=copy.deepcopy(STUDENT_COMFORT_CPT),
            faculty_comfort_cpt=copy.deepcopy(FACULTY_COMFORT_CPT),
            slot_quality_cpt=copy.deepcopy(SLOT_QUALITY_CPT),
            model_source=BBN_MODE_HEURISTIC,
            model_version="1.0.0-heuristic",
            metadata={
                "training_algorithm": "Manual Domain Heuristic Assumptions (Not Learned From Data)",
                "dataset_classification": "none_heuristic",
                "training_records": 0,
                "note": "Original manually defined CPT assumptions preserved for baseline comparison.",
            },
        )
    return _HEURISTIC_MODEL_SINGLETON


def load_trained_bbn(
    model_path: Union[str, Path] = DEFAULT_TRAINED_MODEL_PATH,
    require_min_records: int = MIN_REQUIRED_TRAINING_RECORDS,
    use_cache: bool = True,
) -> BBNModel:
    """
    Loads and strictly validates a saved data-trained BBN model artifact.

    Raises `TrainedBBNLoadError` if the file is missing, unreadable, corrupt,
    has invalid/incomplete CPTs, is not marked as trained, or was trained on
    fewer than `require_min_records` valid training observations.
    """
    path = Path(model_path).resolve()
    if not path.exists() or not path.is_file():
        raise TrainedBBNLoadError(
            f"Trained BBN model file not found at '{path}'. "
            "Run `python train_bbn.py` to train and save the BBN artifact."
        )

    mtime_ns = path.stat().st_mtime_ns
    cache_key = f"{path}::{require_min_records}"
    if use_cache and cache_key in _TRAINED_MODEL_CACHE:
        cached_mtime, cached_model = _TRAINED_MODEL_CACHE[cache_key]
        if cached_mtime == mtime_ns:
            return cached_model

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise TrainedBBNLoadError(f"Failed to parse trained BBN JSON '{path}': {exc}") from exc

    model = BBNModel.from_serializable_dict(payload)
    if model.model_source != BBN_MODE_TRAINED:
        raise TrainedBBNLoadError(
            f"Artifact '{path}' has model_source={model.model_source!r}, expected {BBN_MODE_TRAINED!r}."
        )

    trained_count = int(model.metadata.get("training_records", 0) or 0)
    if trained_count < require_min_records:
        raise TrainedBBNLoadError(
            f"Trained BBN artifact '{path}' reports only {trained_count:,} training records, "
            f"which is below the required minimum of {require_min_records:,}."
        )

    if use_cache:
        _TRAINED_MODEL_CACHE[cache_key] = (mtime_ns, model)
    return model


def get_trained_bbn_status(
    model_path: Union[str, Path] = DEFAULT_TRAINED_MODEL_PATH,
) -> Tuple[bool, Optional[BBNModel], Optional[str]]:
    """
    Non-throwing helper returning `(is_available, trained_model_or_none, warning_or_none)`.
    """
    try:
        model = load_trained_bbn(model_path=model_path)
        return True, model, None
    except TrainedBBNLoadError as exc:
        return False, None, str(exc)


def resolve_bbn_model(
    mode: str = BBN_MODE_TRAINED,
    model_path: Union[str, Path] = DEFAULT_TRAINED_MODEL_PATH,
) -> BBNModel:
    """
    Resolves a `BBNModel` for the requested mode:
      - `'heuristic'`: returns the preserved original heuristic CPT model.
      - `'trained'`:   loads the saved trained BBN artifact; raises `TrainedBBNLoadError`
                       if missing or invalid (never silently pretends heuristic is trained).
      - `'auto'`:      prefers the trained BBN when a valid artifact exists; otherwise emits
                       a `UserWarning` and returns the heuristic model explicitly tagged as
                       `model_source='heuristic'`.
    """
    normalized = str(mode).strip().lower()
    if normalized == BBN_MODE_HEURISTIC:
        return get_heuristic_bbn()
    if normalized == BBN_MODE_TRAINED:
        return load_trained_bbn(model_path=model_path)
    if normalized == "auto":
        ok, trained, err = get_trained_bbn_status(model_path=model_path)
        if ok and trained is not None:
            return trained
        warnings.warn(
            f"Data-trained BBN unavailable ({err}). Falling back to original heuristic CPTs.",
            UserWarning,
            stacklevel=2,
        )
        return get_heuristic_bbn()
    raise ValueError(
        f"Invalid BBN model mode {mode!r}. Expected 'trained', 'heuristic', or 'auto'."
    )


def _get_default_inference_model() -> BBNModel:
    """
    Resolves the preferred BBN model for legacy/default calls when `model=None`.
    Prefers the validated trained artifact when present; otherwise returns the
    heuristic model cleanly.
    """
    ok, trained, _ = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
    if ok and trained is not None:
        return trained
    return get_heuristic_bbn()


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
    model: Optional[BBNModel] = None,
) -> Dict[str, float]:
    """
    Computes the exact posterior distribution P(SlotQuality | evidence) by
    marginalizing (summing) over both hidden nodes: StudentComfort and FacultyComfort.

    If `model` is provided, uses that `BBNModel`'s CPTs (`heuristic` or `trained`);
    otherwise uses the active default model (trained BBN if saved and valid, else heuristic).
    """
    active = model if model is not None else _get_default_inference_model()
    sc_cpt = active.student_comfort_cpt
    fc_cpt = active.faculty_comfort_cpt
    sq_cpt = active.slot_quality_cpt

    sc_key = (time_of_day, session_type, group_load)
    if sc_key not in sc_cpt:
        raise ValueError(f"Invalid StudentComfort parent evidence tuple: {sc_key!r}.")
    if faculty_load not in fc_cpt:
        raise ValueError(f"Invalid FacultyLoad state: {faculty_load!r}.")

    p_student = sc_cpt[sc_key]
    p_faculty = fc_cpt[faculty_load]

    p_good = 0.0
    p_poor = 0.0
    for sc_state in COMFORT_STATES:
        for fc_state in COMFORT_STATES:
            joint_hidden_prob = p_student[sc_state] * p_faculty[fc_state]
            sq_dist = sq_cpt[(sc_state, fc_state)]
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
    model: Optional[BBNModel] = None,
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
        model=model,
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
    spanned = _extract_attr(slot_or_slots, "spanned_slots", default=None)
    if isinstance(spanned, (list, tuple)) and spanned:
        day = str(_extract_attr(spanned[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in spanned]
        return day, periods

    if isinstance(slot_or_slots, (list, tuple)):
        if not slot_or_slots:
            raise ValueError("Candidate slot sequence cannot be empty.")
        day = str(_extract_attr(slot_or_slots[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in slot_or_slots]
        return day, periods

    consec = _extract_attr(task, "consecutive_slots", default=None)
    if isinstance(consec, (list, tuple)) and len(consec) > 0:
        day = str(_extract_attr(consec[0], "day", default="") or "").strip()
        periods = [int(_extract_attr(s, "period", default=1)) for s in consec]
        return day, periods

    explicit_periods = _extract_attr(slot_or_slots, "periods", default=None)
    if isinstance(explicit_periods, (list, tuple)) and len(explicit_periods) > 0:
        day = _resolve_entry_day(slot_or_slots, slot_lookup=slot_lookup)
        return day, [int(p) for p in explicit_periods]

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
    model: Optional[BBNModel] = None,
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

    active_model = model if model is not None else _get_default_inference_model()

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
            model=active_model,
        )
        for period in occupied_periods
    ]
    return round(sum(period_scores) / len(period_scores), 6)


def make_slot_scorer(model: BBNModel) -> Callable[..., float]:
    """Returns a `scheduler.py`-compatible slot scorer bound to a specific `BBNModel`."""
    def _bound_scorer(
        task: Any,
        slot_or_slots: Any,
        room_or_timetable: Any = None,
        timetable: Optional[Sequence[Any]] = None,
    ) -> float:
        return score_slot(
            task=task,
            slot_or_slots=slot_or_slots,
            room_or_timetable=room_or_timetable,
            timetable=timetable,
            model=model,
        )
    return _bound_scorer


def evaluate_timetable_sessions(
    timetable: Sequence[Any],
    slots: Optional[Sequence[Dict[str, Any]]] = None,
    model: Optional[BBNModel] = None,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """
    Evaluates the BBN score and evidence states for every session in a completed
    timetable (evaluated sequentially against the partial timetable at the moment each
    session was placed by the solver, matching the exact scores used during search).

    Returns:
        `(per_task_details, average_score)` where `per_task_details` maps `task_id` to
        a dictionary with `bbn_score`, `time_of_day`, `session_type`, `group_load`,
        `faculty_load`, and `model_source`, and `average_score` is the mean BBN score.
    """
    if not timetable:
        return {}, 0.0

    active_model = model if model is not None else _get_default_inference_model()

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
                model=active_model,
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
            "model_source": active_model.model_source,
        }

    avg_score = round(sum(scores) / len(scores), 4) if scores else 0.0
    return details_by_task, avg_score
