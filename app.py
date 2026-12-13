"""
app.py — Streamlit Frontend and Integration Module (Student 3)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking
+ Bayesian Belief Network (BBN) Soft-Preference Slot Ranking

Modern editorial academic UI featuring:
- Refined dark slate sidebar shell & elevated card layout
- Dashboard with KPI cards, live validation status, subject allocation & faculty load bars
- Visual Time-Slot Matrix and Student Group cards
- Subject cards with resource chips & Faculty Availability heatmap matrix
- Classroom & Laboratory facility showcase cards
- Interactive Bayesian Belief Network (BBN) page with crisp inline SVG DAG diagram,
  live "What-If" slot score calculator (showing all 4 marginalization terms), and
  heatbar Conditional Probability Tables (CPTs)
- Generate Timetable with live Baseline CSP vs. BBN side-by-side comparison
- Color-coded visual Weekly Timetable Grid cards with lab badges & per-session BBN score pills,
  per-session BBN score bar visualization, detailed table, and CSV export
"""

from __future__ import annotations

import copy
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

import pandas as pd

try:
    import streamlit as st
except ImportError:  # Allows importing state controller in headless test environments
    st = None  # type: ignore[assignment]

from bbn import (
    BBN_EDGES,
    BBN_MODE_CSP_ONLY,
    BBN_MODE_HEURISTIC,
    BBN_MODE_TRAINED,
    BBN_STRUCTURE,
    COMFORT_STATES,
    DEFAULT_EVALUATION_METRICS_PATH,
    DEFAULT_TRAINED_MODEL_PATH,
    DEFAULT_TRAINING_METADATA_PATH,
    FACULTY_COMFORT_CPT,
    LOAD_STATES,
    SESSION_TYPE_STATES,
    SLOT_QUALITY_CPT,
    STUDENT_COMFORT_CPT,
    TIME_OF_DAY_STATES,
    BBNModel,
    evaluate_timetable_sessions,
    get_heuristic_bbn,
    get_trained_bbn_status,
    infer_slot_quality_distribution,
)
from constraints import validate_input_data
from data import load_data_from_json, load_sample_data
from evaluate_bbn import (
    DEFAULT_DATASET_META_PATH,
    DEFAULT_DEMANDING_DATA_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    compare_scheduling_modes,
)
from timetable_utils import (
    CANONICAL_DAY_ORDER,
    PipelineExecutionOutcome,
    build_master_schedule_dataframe,
    build_weekly_grid_dataframe,
    compute_config_signature,
    compute_dashboard_metrics,
    compute_workload_breakdowns,
    delete_subject_from_dataset,
    export_timetable_to_csv,
    restore_subject_to_dataset,
    run_scheduling_pipeline,
)


# ============================================================================
# Compatibility & Safe HTML Rendering Helpers
# ============================================================================

def _full_width_kwargs() -> Dict[str, Any]:
    """Uses `width='stretch'` on Streamlit >= 1.50 to avoid deprecation warnings."""
    if st is None:
        return {}
    try:
        parts = tuple(int(p) for p in str(st.__version__).split(".")[:2])
        if parts >= (1, 50):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


def _esc(val: Any) -> str:
    """HTML-escapes dynamic values cleanly."""
    return html.escape(str(val if val is not None else ""), quote=True)


def _html(markup: str) -> None:
    """Renders HTML safely without triggering CommonMark 4-space code blocks."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def _safe_widget_key_token(val: Any) -> str:
    """Converts an entity ID into a clean Streamlit widget key token."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(val or "").strip())
    return cleaned.strip("_") or "item"


def _extract_field(obj: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(obj, dict) and k in obj and obj[k] is not None:
            return obj[k]
        if hasattr(obj, k) and getattr(obj, k) is not None:
            return getattr(obj, k)
    return default


def _sort_days(days: Sequence[str]) -> List[str]:
    unique_days = list(dict.fromkeys(d for d in days if d))
    rank = {d.lower(): i for i, d in enumerate(CANONICAL_DAY_ORDER)}
    return sorted(unique_days, key=lambda d: (rank.get(d.lower(), 99), d))


# Soft pastel subject palette: (card_bg, accent_border, title_ink, meta_ink, pill_bg)
SUBJECT_PALETTE: List[Tuple[str, str, str, str, str]] = [
    ("#EEF2FF", "#4F46E5", "#1E1B4B", "#4338CA", "#E0E7FF"),  # Indigo
    ("#F0FDFA", "#0D9488", "#134E4A", "#0F766E", "#CCFBF1"),  # Teal
    ("#FFFBEB", "#D97706", "#78350F", "#B45309", "#FEF3C7"),  # Amber
    ("#F0F9FF", "#0284C7", "#0C4A6E", "#0369A1", "#E0F2FE"),  # Sky
    ("#F5F3FF", "#7C3AED", "#2E1065", "#6D28D9", "#EDE9FE"),  # Violet
    ("#FFF1F2", "#E11D48", "#881337", "#BE123C", "#FFE4E6"),  # Rose
    ("#ECFDF5", "#059669", "#064E3B", "#047857", "#D1FAE5"),  # Emerald
    ("#FFF7ED", "#EA580C", "#7C2D12", "#C2410C", "#FFEDD5"),  # Orange
]


def _subject_colors(subject_id: str) -> Tuple[str, str, str, str, str]:
    key = subject_id.strip().upper()
    digest = sum((i + 1) * ord(ch) for i, ch in enumerate(key))
    return SUBJECT_PALETTE[digest % len(SUBJECT_PALETTE)]


def _score_badge_style(score: float) -> Tuple[str, str, str]:
    """Returns (bg, text, label) for a BBN slot quality probability."""
    if score >= 0.80:
        return ("#DCFCE7", "#166534", "High")
    if score >= 0.60:
        return ("#FEF3C7", "#92400E", "Moderate")
    return ("#FFE4E6", "#9F1239", "Low")


# ============================================================================
# Session-State Controller (Testable Both in Streamlit and Headless Unit Tests)
# ============================================================================

class TimetableSessionStateManager:
    """
    Manages the frontend's configuration and result state inside `st.session_state`
    (or any dictionary-like mapping during automated testing).

    Guarantees:
    - User configuration edits persist across Streamlit reruns.
    - Modifying any slot, group, room, faculty, subject, or the BBN toggle marks
      the previous timetable result as outdated (`is_result_outdated() == True`)
      so an old timetable is never mistaken for a freshly generated one.
    - Loading sample data resets the configuration to `data/sample_data.json`.
    """

    def __init__(self, state_store: MutableMapping[str, Any]) -> None:
        self.store = state_store
        self.ensure_initialized()

    def ensure_initialized(self) -> None:
        if "raw_data" not in self.store or not isinstance(self.store["raw_data"], dict):
            self.store["raw_data"] = copy.deepcopy(load_sample_data())
        if "last_outcome" not in self.store:
            self.store["last_outcome"] = None
        if "last_generated_signature" not in self.store:
            self.store["last_generated_signature"] = ""
        if "max_nodes" not in self.store:
            self.store["max_nodes"] = 50_000
        if "enable_forward_checking" not in self.store:
            self.store["enable_forward_checking"] = True
        if "use_bbn" not in self.store:
            self.store["use_bbn"] = False
        if "bbn_source" not in self.store:
            self.store["bbn_source"] = BBN_MODE_TRAINED
        if "active_section" not in self.store:
            self.store["active_section"] = "Dashboard"
        if "comparison_snapshot" not in self.store:
            self.store["comparison_snapshot"] = None
        if "comparison_signature" not in self.store:
            self.store["comparison_signature"] = ""
        if "pending_delete_subject" not in self.store:
            self.store["pending_delete_subject"] = None
        if "last_deleted_subject" not in self.store:
            self.store["last_deleted_subject"] = None
        if "subject_action_feedback" not in self.store:
            self.store["subject_action_feedback"] = None
        if "outdated_reason" not in self.store:
            self.store["outdated_reason"] = None

    @property
    def use_bbn(self) -> bool:
        return bool(self.store.get("use_bbn", False))

    @property
    def bbn_mode(self) -> str:
        """Returns active scheduling mode: 'csp_only', 'trained', or 'heuristic'."""
        if not self.use_bbn:
            return BBN_MODE_CSP_ONLY
        src = str(self.store.get("bbn_source", BBN_MODE_TRAINED)).strip().lower()
        return src if src in (BBN_MODE_TRAINED, BBN_MODE_HEURISTIC) else BBN_MODE_TRAINED

    def set_use_bbn(self, enabled: bool) -> None:
        """Toggles BBN slot ranking; changes `current_signature()` so prior results become outdated."""
        self.store["use_bbn"] = bool(enabled)

    def set_bbn_mode(self, mode: str) -> None:
        """Sets explicit scheduling mode ('csp_only', 'heuristic', or 'trained')."""
        norm = str(mode).strip().lower()
        if norm == BBN_MODE_CSP_ONLY:
            self.store["use_bbn"] = False
        elif norm in (BBN_MODE_HEURISTIC, BBN_MODE_TRAINED):
            self.store["use_bbn"] = True
            self.store["bbn_source"] = norm
        else:
            raise ValueError(f"Unsupported BBN mode: {mode!r}.")

    @property
    def raw_data(self) -> Dict[str, Any]:
        return self.store["raw_data"]

    @property
    def last_outcome(self) -> Optional[PipelineExecutionOutcome]:
        return self.store.get("last_outcome")

    def current_signature(self) -> str:
        return compute_config_signature(
            self.raw_data,
            use_bbn=self.use_bbn,
            bbn_mode=self.bbn_mode,
        )

    def is_result_outdated(self) -> bool:
        """
        Returns True if a timetable was previously generated, but the user has
        since modified the configuration inputs or toggled BBN slot ranking.
        """
        last_sig = self.store.get("last_generated_signature", "")
        if not last_sig or self.last_outcome is None:
            return False
        return last_sig != self.current_signature()

    def dataset_signature(self) -> str:
        """SHA-256 fingerprint of `raw_data` alone (used to detect stale 3-mode comparisons)."""
        return compute_config_signature(
            self.raw_data,
            use_bbn=False,
            bbn_mode=BBN_MODE_CSP_ONLY,
        )

    def is_comparison_outdated(self) -> bool:
        """
        Returns True if a 3-mode comparison snapshot exists from an earlier
        dataset signature that no longer matches the active dataset.
        """
        snap = self.store.get("comparison_snapshot")
        if not snap:
            return False
        snap_sig = str(snap.get("config_signature") or self.store.get("comparison_signature") or "")
        if not snap_sig:
            return False
        return snap_sig != self.dataset_signature()

    def load_sample_dataset(self) -> Dict[str, Any]:
        """Reloads `data/sample_data.json` into session state and clears stale results."""
        sample = copy.deepcopy(load_sample_data())
        self.store["raw_data"] = sample
        self.store["last_outcome"] = None
        self.store["last_generated_signature"] = ""
        self.store["comparison_snapshot"] = None
        self.store["comparison_signature"] = ""
        self.store["pending_delete_subject"] = None
        self.store["last_deleted_subject"] = None
        self.store["subject_action_feedback"] = None
        self.store["outdated_reason"] = None
        return sample

    def load_custom_dataset(self, custom_data: Dict[str, Any]) -> None:
        """Replaces active configuration with a user-supplied JSON dictionary."""
        self.store["raw_data"] = copy.deepcopy(custom_data)
        self.store["comparison_snapshot"] = None
        self.store["comparison_signature"] = ""
        self.store["pending_delete_subject"] = None
        self.store["last_deleted_subject"] = None
        self.store["subject_action_feedback"] = None
        self.store["outdated_reason"] = None

    # --- Configuration Mutators ---

    def add_or_update_slot(
        self, slot_id: str, day: str, period: int, start: str, end: str
    ) -> None:
        slots = list(self.raw_data.get("slots") or [])
        new_entry = {
            "id": slot_id.strip(),
            "day": day.strip(),
            "period": int(period),
            "start": start.strip(),
            "end": end.strip(),
        }
        updated = False
        for idx, s in enumerate(slots):
            if str(s.get("id") or s.get("slot_id") or "").strip() == new_entry["id"]:
                slots[idx] = new_entry
                updated = True
                break
        if not updated:
            slots.append(new_entry)
        self.raw_data["slots"] = slots
        self.store["comparison_snapshot"] = None

    def remove_slot(self, slot_id: str) -> None:
        target = slot_id.strip()
        self.raw_data["slots"] = [
            s for s in (self.raw_data.get("slots") or [])
            if str(s.get("id") or s.get("slot_id") or "").strip() != target
        ]
        self.store["comparison_snapshot"] = None

    def add_or_update_group(self, group_id: str, name: str, size: int) -> None:
        groups = list(self.raw_data.get("groups") or [])
        new_entry = {"id": group_id.strip(), "name": name.strip(), "size": int(size)}
        updated = False
        for idx, g in enumerate(groups):
            if str(g.get("id") or g.get("group_id") or "").strip() == new_entry["id"]:
                groups[idx] = new_entry
                updated = True
                break
        if not updated:
            groups.append(new_entry)
        self.raw_data["groups"] = groups
        self.store["comparison_snapshot"] = None

    def add_or_update_faculty(
        self,
        faculty_id: str,
        name: str,
        available_slots: List[str],
        department: str = "CSE",
    ) -> None:
        faculty = list(self.raw_data.get("faculty") or [])
        new_entry = {
            "id": faculty_id.strip(),
            "name": name.strip(),
            "department": department.strip(),
            "available_slots": [s.strip() for s in available_slots if s.strip()],
        }
        updated = False
        for idx, f in enumerate(faculty):
            if str(f.get("id") or f.get("faculty_id") or "").strip() == new_entry["id"]:
                faculty[idx] = new_entry
                updated = True
                break
        if not updated:
            faculty.append(new_entry)
        self.raw_data["faculty"] = faculty
        self.store["comparison_snapshot"] = None

    def add_or_update_subject(
        self,
        subject_id: str,
        name: str,
        faculty_id: str,
        group_id: str,
        weekly_sessions: int,
        duration: int = 1,
        room_type: str = "classroom",
        required_capacity: int = 50,
        required_resources: Optional[List[str]] = None,
    ) -> None:
        subjects = list(self.raw_data.get("subjects") or [])
        new_entry = {
            "id": subject_id.strip(),
            "name": name.strip(),
            "faculty_id": faculty_id.strip(),
            "group_id": group_id.strip(),
            "weekly_sessions": int(weekly_sessions),
            "duration": int(duration),
            "room_type": room_type.strip().lower(),
            "required_capacity": int(required_capacity),
            "required_resources": [r.strip().lower() for r in (required_resources or []) if r.strip()],
        }
        updated = False
        for idx, sub in enumerate(subjects):
            existing_id = str(sub.get("id") or sub.get("subject_id") or "").strip()
            existing_grp = str(sub.get("group_id") or sub.get("student_group") or "").strip()
            if existing_id == new_entry["id"] and existing_grp == new_entry["group_id"]:
                subjects[idx] = new_entry
                updated = True
                break
        if not updated:
            subjects.append(new_entry)
        self.raw_data["subjects"] = subjects
        if self.store.get("outdated_reason"):
            self.store["outdated_reason"] = None

    def delete_subject(
        self,
        subject_id: str,
        group_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Deletes a subject or laboratory course from the active session dataset
        via `delete_subject_from_dataset()`, preserves all shared resources
        (faculty, rooms, groups, slots), stores temporary Undo history, and
        marks any previously generated timetable & comparison snapshot outdated.
        """
        had_prior_timetable = (
            self.last_outcome is not None and bool(self.store.get("last_generated_signature", ""))
        )
        result = delete_subject_from_dataset(self.raw_data, subject_id, group_id=group_id)
        if not result.get("deleted"):
            self.store["pending_delete_subject"] = None
            return {
                **result,
                "timetable_outdated": self.is_result_outdated(),
                "outdated_message": None,
            }

        removed = result["subject"]
        removed_id = str(removed.get("id") or removed.get("subject_id") or subject_id).strip()
        self.store["raw_data"] = result["updated_data"]
        self.store["pending_delete_subject"] = None
        self.store["last_deleted_subject"] = {
            "subject": copy.deepcopy(removed),
            "index": result["removed_index"],
        }

        timetable_outdated = self.is_result_outdated()
        outdated_message: Optional[str] = None
        if had_prior_timetable and timetable_outdated:
            outdated_message = (
                f"Subject {removed_id} has been deleted. Your existing timetable is outdated. "
                "Please regenerate the timetable to reflect the updated dataset."
            )
            self.store["outdated_reason"] = outdated_message

        return {
            **result,
            "timetable_outdated": timetable_outdated,
            "outdated_message": outdated_message,
        }

    def undo_last_subject_deletion(self) -> Dict[str, Any]:
        """
        Restores the most recently deleted subject back to its original position
        in the active dataset, preventing duplicates and invalidating any affected
        timetable.
        """
        undo_entry = self.store.get("last_deleted_subject")
        if not isinstance(undo_entry, dict) or not isinstance(undo_entry.get("subject"), dict):
            return {
                "restored": False,
                "message": "No deleted subject available to undo.",
                "timetable_outdated": self.is_result_outdated(),
            }

        res = restore_subject_to_dataset(
            self.raw_data,
            undo_entry["subject"],
            index=undo_entry.get("index"),
        )
        if not res.get("restored"):
            return {
                **res,
                "timetable_outdated": self.is_result_outdated(),
            }

        restored_sub = res["subject"]
        restored_id = str(restored_sub.get("id") or restored_sub.get("subject_id") or "").strip()
        self.store["raw_data"] = res["updated_data"]
        self.store["last_deleted_subject"] = None

        timetable_outdated = self.is_result_outdated()
        if timetable_outdated:
            self.store["outdated_reason"] = (
                f"Subject {restored_id} has been restored. Your existing timetable is outdated. "
                "Please regenerate the timetable to include it."
            )
        else:
            self.store["outdated_reason"] = None

        return {
            **res,
            "timetable_outdated": timetable_outdated,
        }

    def add_or_update_room(
        self,
        room_id: str,
        name: str,
        room_type: str,
        capacity: int,
        available_slots: List[str],
        resources: Optional[List[str]] = None,
    ) -> None:
        rooms = list(self.raw_data.get("rooms") or [])
        new_entry = {
            "id": room_id.strip(),
            "name": name.strip(),
            "type": room_type.strip().lower(),
            "capacity": int(capacity),
            "resources": [r.strip().lower() for r in (resources or []) if r.strip()],
            "available_slots": [s.strip() for s in available_slots if s.strip()],
        }
        updated = False
        for idx, r in enumerate(rooms):
            if str(r.get("id") or r.get("room_id") or "").strip() == new_entry["id"]:
                rooms[idx] = new_entry
                updated = True
                break
        if not updated:
            rooms.append(new_entry)
        self.raw_data["rooms"] = rooms
        self.store["comparison_snapshot"] = None

    # --- Explicit Generation / Regeneration Trigger ---

    def generate_or_regenerate_timetable(
        self,
        custom_scheduler_fn: Optional[Any] = None,
        custom_timetable_validator_fn: Optional[Any] = None,
    ) -> PipelineExecutionOutcome:
        """
        Runs the full validation + backtracking + post-audit pipeline on the
        current `raw_data` and stores the resulting `PipelineExecutionOutcome`
        in session state.
        """
        kwargs: Dict[str, Any] = {
            "raw_data": self.raw_data,
            "max_nodes": int(self.store.get("max_nodes", 50_000)),
            "enable_forward_checking": bool(self.store.get("enable_forward_checking", True)),
            "use_bbn": self.use_bbn,
            "bbn_mode": self.bbn_mode,
        }
        if custom_scheduler_fn is not None:
            kwargs["scheduler_fn"] = custom_scheduler_fn
        if custom_timetable_validator_fn is not None:
            kwargs["timetable_validator_fn"] = custom_timetable_validator_fn

        outcome = run_scheduling_pipeline(**kwargs)
        self.store["last_outcome"] = outcome
        self.store["last_generated_signature"] = outcome.config_signature
        self.store["outdated_reason"] = None
        return outcome


# ============================================================================
# BBN Table Builders (Testable Without Streamlit)
# ============================================================================

def build_bbn_structure_dataframe() -> pd.DataFrame:
    """Builds a summary DataFrame of the BBN nodes, roles, states, and parent links."""
    rows: List[Dict[str, str]] = []
    for node_name, meta in BBN_STRUCTURE.items():
        rows.append(
            {
                "Node": node_name,
                "Role": str(meta["role"]).capitalize(),
                "States": ", ".join(meta["states"]),
                "Parents": ", ".join(meta["parents"]) if meta["parents"] else "— (Root Evidence)",
                "Description": str(meta["description"]),
            }
        )
    return pd.DataFrame(rows)


def build_bbn_cpt_dataframes(model: Optional[BBNModel] = None) -> Dict[str, pd.DataFrame]:
    """
    Converts the three BBN Conditional Probability Tables into readable DataFrames.
    Uses `model`'s CPTs when supplied, or the preserved original heuristic CPTs by default.
    """
    sc_cpt = model.student_comfort_cpt if model is not None else STUDENT_COMFORT_CPT
    fc_cpt = model.faculty_comfort_cpt if model is not None else FACULTY_COMFORT_CPT
    sq_cpt = model.slot_quality_cpt if model is not None else SLOT_QUALITY_CPT

    sc_rows = [
        {
            "TimeOfDay": tod,
            "SessionType": stype,
            "GroupLoad": gload,
            "P(StudentComfort = high)": round(float(probs["high"]), 4),
            "P(StudentComfort = low)": round(float(probs["low"]), 4),
        }
        for (tod, stype, gload), probs in sc_cpt.items()
    ]
    fc_rows = [
        {
            "FacultyLoad": fload,
            "P(FacultyComfort = high)": round(float(probs["high"]), 4),
            "P(FacultyComfort = low)": round(float(probs["low"]), 4),
        }
        for fload, probs in fc_cpt.items()
    ]
    sq_rows = [
        {
            "StudentComfort": sc,
            "FacultyComfort": fc,
            "P(SlotQuality = good)": round(float(probs["good"]), 4),
            "P(SlotQuality = poor)": round(float(probs["poor"]), 4),
        }
        for (sc, fc), probs in sq_cpt.items()
    ]
    return {
        "StudentComfort": pd.DataFrame(sc_rows),
        "FacultyComfort": pd.DataFrame(fc_rows),
        "SlotQuality": pd.DataFrame(sq_rows),
    }


def _load_json_artifact_safe(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# ============================================================================
# Design System CSS Injection
# ============================================================================

def _inject_custom_css() -> None:
    """Injects typography, refined dark sidebar shell, cards, tables, and timetable grid CSS."""
    css = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --bg-canvas: #F6F8FC;
  --bg-surface: #FFFFFF;
  --bg-sidebar: #0B1120;
  --bg-sidebar-elevated: #151F32;
  --border-subtle: #E2E8F0;
  --border-strong: #CBD5E1;
  --ink-primary: #0F172A;
  --ink-secondary: #475569;
  --ink-muted: #64748B;
  --accent: #4F46E5;
  --accent-hover: #4338CA;
  --accent-soft: #EEF2FF;
  --teal: #0D9488;
  --teal-soft: #F0FDFA;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-card: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px -10px rgba(15, 23, 42, 0.07);
  --shadow-hover: 0 4px 12px rgba(79, 70, 229, 0.08), 0 12px 28px -10px rgba(15, 23, 42, 0.10);
  --radius-md: 12px;
  --radius-lg: 16px;
}

html, body, [class*="css"], .stApp {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  color: var(--ink-primary);
}

.stApp {
  background: radial-gradient(circle at 85% 0%, rgba(79, 70, 229, 0.045) 0%, transparent 45%),
              radial-gradient(circle at 15% 20%, rgba(13, 148, 136, 0.035) 0%, transparent 40%),
              var(--bg-canvas) !important;
}

/* Main container spacing */
.block-container {
  padding-top: 1.75rem !important;
  padding-bottom: 3rem !important;
  padding-left: 2.25rem !important;
  padding-right: 2.25rem !important;
  max-width: 1380px !important;
}

/* Keep top Streamlit header sleek and unobtrusive */
header[data-testid="stHeader"] {
  background: rgba(246, 248, 252, 0.72) !important;
  backdrop-filter: blur(10px) !important;
  border-bottom: 1px solid rgba(226, 232, 240, 0.6) !important;
}

/* ==================== DARK SLATE SIDEBAR ==================== */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0B1120 0%, #111A2E 60%, #0F172A 100%) !important;
  border-right: 1px solid #1E293B !important;
}

section[data-testid="stSidebar"] > div:first-child {
  padding-top: 1.25rem !important;
}

section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] small,
section[data-testid="stSidebar"] .stMarkdown {
  color: #E2E8F0 !important;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
  color: #F8FAFC !important;
  font-weight: 700 !important;
  letter-spacing: -0.01em !important;
}

section[data-testid="stSidebar"] hr {
  border-color: rgba(148, 163, 184, 0.16) !important;
  margin: 1rem 0 !important;
}

/* Sidebar Radio as sleek navigation menu */
section[data-testid="stSidebar"] div[role="radiogroup"] {
  gap: 0.28rem !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  background: transparent !important;
  border: 1px solid transparent !important;
  border-radius: 10px !important;
  padding: 0.54rem 0.78rem !important;
  margin: 0 !important;
  transition: all 0.16s ease !important;
  cursor: pointer !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: rgba(255, 255, 255, 0.06) !important;
  border-color: rgba(148, 163, 184, 0.18) !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(135deg, rgba(79, 70, 229, 0.92), rgba(67, 56, 202, 0.96)) !important;
  border-color: rgba(129, 140, 248, 0.45) !important;
  box-shadow: 0 4px 14px rgba(79, 70, 229, 0.35) !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
  color: #FFFFFF !important;
  font-weight: 600 !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
  display: none !important;
}

/* Sidebar Buttons */
section[data-testid="stSidebar"] button[kind="secondary"] {
  background: #17223B !important;
  color: #F8FAFC !important;
  border: 1px solid #2A3B5E !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  transition: all 0.16s ease !important;
}

section[data-testid="stSidebar"] button[kind="secondary"]:hover {
  background: #1F2E4D !important;
  border-color: #6366F1 !important;
  color: #FFFFFF !important;
}

/* Sidebar Number Input */
section[data-testid="stSidebar"] input[type="number"] {
  background: #151F32 !important;
  color: #F8FAFC !important;
  border-color: #2A3B5E !important;
  font-family: 'JetBrains Mono', monospace !important;
}

section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"],
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: #151F32 !important;
  border-color: #2A3B5E !important;
  border-radius: 9px !important;
  color: #F8FAFC !important;
}

section[data-testid="stSidebar"] [data-testid="stNumberInputStepDown"],
section[data-testid="stSidebar"] [data-testid="stNumberInputStepUp"] {
  background: #1E293B !important;
  color: #E2E8F0 !important;
  border-color: #2A3B5E !important;
}

/* Sidebar File Uploader */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
  background: #131D31 !important;
  border: 1.5px dashed #334155 !important;
  border-radius: 11px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
  background: #1E293B !important;
  color: #F8FAFC !important;
  border: 1px solid #475569 !important;
  border-radius: 8px !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] small {
  color: #CBD5E1 !important;
}

/* Sidebar Checkbox Cards */
section[data-testid="stSidebar"] [data-testid="stCheckbox"] {
  background: rgba(30, 41, 59, 0.55);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 10px;
  padding: 0.45rem 0.65rem;
  margin-bottom: 0.45rem;
}

section[data-testid="stSidebar"] [data-testid="stCheckbox"]:has(input:checked) {
  background: rgba(13, 148, 136, 0.16);
  border-color: rgba(45, 212, 191, 0.42);
}

section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {
  fill: #94A3B8 !important;
  color: #94A3B8 !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {
  color: #CBD5E1 !important;
  fill: #CBD5E1 !important;
}

/* Main area input polish */
section[data-testid="stMain"] [data-baseweb="select"] > div,
section[data-testid="stMain"] [data-baseweb="input"] {
  background-color: #FFFFFF !important;
  border-color: #CBD5E1 !important;
  border-radius: 9px !important;
}

.algo-card code {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  background: #F0FDFA;
  color: #0F766E;
  padding: 0.08rem 0.36rem;
  border-radius: 5px;
  border: 1px solid #CCFBF1;
}

/* Sidebar brand block */
.sb-brand {
  display: flex;
  align-items: center;
  gap: 0.72rem;
  padding: 0.25rem 0.25rem 0.9rem 0.25rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  margin-bottom: 0.95rem;
}
.sb-logo {
  width: 38px;
  height: 38px;
  border-radius: 11px;
  background: linear-gradient(135deg, #6366F1 0%, #0D9488 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 1.1rem;
  font-weight: 800;
  color: #FFFFFF;
  box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
  flex-shrink: 0;
}
.sb-title {
  font-size: 0.96rem;
  font-weight: 800;
  color: #F8FAFC;
  line-height: 1.18;
  letter-spacing: -0.01em;
}
.sb-sub {
  font-size: 0.71rem;
  color: #94A3B8;
  font-weight: 500;
  margin-top: 2px;
}
.sb-section-label {
  font-size: 0.68rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #64748B !important;
  margin: 0.6rem 0 0.35rem 0.2rem;
}

/* ==================== MAIN BUTTONS, TABS, EXPANDERS ==================== */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #4F46E5 0%, #4338CA 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 11px !important;
  padding: 0.62rem 1.25rem !important;
  font-weight: 700 !important;
  letter-spacing: -0.01em !important;
  box-shadow: 0 4px 14px rgba(79, 70, 229, 0.28) !important;
  transition: all 0.18s ease !important;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 8px 20px rgba(79, 70, 229, 0.36) !important;
  filter: brightness(1.04);
}

.stButton > button[kind="secondary"] {
  background: #FFFFFF !important;
  color: #1E293B !important;
  border: 1px solid #CBD5E1 !important;
  border-radius: 11px !important;
  font-weight: 600 !important;
  box-shadow: var(--shadow-sm) !important;
  transition: all 0.16s ease !important;
}

.stButton > button[kind="secondary"]:hover {
  border-color: #4F46E5 !important;
  color: #4F46E5 !important;
  background: #F8FAFF !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 0.35rem !important;
  background: #EEF2F7 !important;
  padding: 0.3rem !important;
  border-radius: 12px !important;
  border: 1px solid #E2E8F0 !important;
}

.stTabs [data-baseweb="tab"] {
  border-radius: 9px !important;
  padding: 0.45rem 0.95rem !important;
  font-weight: 600 !important;
  font-size: 0.86rem !important;
  color: #475569 !important;
  background: transparent !important;
}

.stTabs [aria-selected="true"] {
  background: #FFFFFF !important;
  color: #4F46E5 !important;
  box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
  display: none !important;
}

/* Expanders */
details[data-testid="stExpander"] {
  background: #FFFFFF !important;
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  box-shadow: var(--shadow-sm) !important;
  overflow: hidden;
}

details[data-testid="stExpander"] summary {
  font-weight: 600 !important;
  color: var(--ink-primary) !important;
}

/* Native DataFrames */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border-subtle) !important;
  border-radius: var(--radius-md) !important;
  overflow: hidden !important;
  box-shadow: var(--shadow-sm) !important;
  background: #FFFFFF !important;
}

/* Alerts */
[data-testid="stAlert"] {
  border-radius: 12px !important;
  border-width: 1px !important;
}

/* Native Metrics polish (when used) */
[data-testid="stMetric"] {
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 13px;
  padding: 0.85rem 1rem;
  box-shadow: var(--shadow-sm);
}

/* ==================== CUSTOM EDITORIAL COMPONENTS ==================== */
.hero-banner {
  background: linear-gradient(125deg, #0F172A 0%, #1E293B 55%, #1E1B4B 100%);
  border-radius: 18px;
  padding: 1.55rem 1.9rem;
  color: #F8FAFC;
  box-shadow: 0 12px 32px -14px rgba(15, 23, 42, 0.45);
  margin-bottom: 1.35rem;
  position: relative;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.16);
}
.hero-banner::after {
  content: "";
  position: absolute;
  top: -60px;
  right: -60px;
  width: 240px;
  height: 240px;
  border-radius: 50%;
  background: radial-gradient(circle, rgba(99, 102, 241, 0.35) 0%, transparent 70%);
  pointer-events: none;
}
.hero-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin-bottom: 0.55rem;
}
.hero-eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  color: #A5B4FC;
}
.hero-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}
.hero-pill {
  font-size: 0.73rem;
  font-weight: 600;
  padding: 0.24rem 0.65rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.16);
  background: rgba(255, 255, 255, 0.08);
  color: #E2E8F0;
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.hero-pill.bbn-on {
  background: rgba(20, 184, 166, 0.18);
  border-color: rgba(45, 212, 191, 0.5);
  color: #99F6E4;
}
.hero-pill.valid-ok {
  background: rgba(34, 197, 94, 0.16);
  border-color: rgba(74, 222, 128, 0.45);
  color: #BBF7D0;
}
.hero-pill.valid-err {
  background: rgba(244, 63, 94, 0.2);
  border-color: rgba(251, 113, 133, 0.5);
  color: #FECDD3;
}
.hero-title {
  font-size: 1.72rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  margin: 0;
  color: #FFFFFF;
  line-height: 1.18;
}
.hero-desc {
  font-size: 0.9rem;
  color: #CBD5E1;
  margin: 0.45rem 0 0 0;
  max-width: 820px;
  line-height: 1.5;
}

.section-heading {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 0.35rem 0 0.85rem 0;
}
.section-heading h2 {
  font-size: 1.25rem !important;
  font-weight: 800 !important;
  color: #0F172A !important;
  letter-spacing: -0.02em !important;
  margin: 0 !important;
}
.section-heading span {
  font-size: 0.82rem;
  color: #64748B;
  font-weight: 500;
}

/* KPI Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.9rem;
  margin-bottom: 1.15rem;
}
.kpi-grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1.1rem;
}
@media (max-width: 980px) {
  .kpi-grid, .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
  background: var(--bg-surface);
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  padding: 1.05rem 1.15rem;
  box-shadow: var(--shadow-card);
  transition: transform 0.16s ease, box-shadow 0.16s ease;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.kpi-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-hover);
}
.kpi-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.45rem;
}
.kpi-label {
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.055em;
  color: #64748B;
}
.kpi-icon {
  width: 30px;
  height: 30px;
  border-radius: 8px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 0.92rem;
  font-weight: 700;
}
.kpi-value {
  font-size: 1.75rem;
  font-weight: 800;
  color: #0F172A;
  letter-spacing: -0.03em;
  line-height: 1.12;
  font-family: 'Plus Jakarta Sans', sans-serif;
}
.kpi-value.mono {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.55rem;
}
.kpi-sub {
  font-size: 0.78rem;
  color: #64748B;
  margin-top: 0.25rem;
  font-weight: 500;
}
.kpi-card.highlight-teal {
  background: linear-gradient(135deg, #F0FDFA 0%, #FFFFFF 100%);
  border-color: #99F6E4;
}
.kpi-card.highlight-indigo {
  background: linear-gradient(135deg, #EEF2FF 0%, #FFFFFF 100%);
  border-color: #C7D2FE;
}

/* Generic elevated card */
.ui-card {
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 15px;
  padding: 1.15rem 1.3rem;
  box-shadow: var(--shadow-card);
  margin-bottom: 1rem;
}
.ui-card-title {
  font-size: 0.95rem;
  font-weight: 700;
  color: #0F172A;
  margin: 0 0 0.2rem 0;
}
.ui-card-sub {
  font-size: 0.79rem;
  color: #64748B;
  margin: 0 0 0.85rem 0;
}

/* Horizontal progress bar rows */
.bar-row {
  margin-bottom: 0.72rem;
}
.bar-row:last-child { margin-bottom: 0; }
.bar-meta {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 0.82rem;
  margin-bottom: 0.24rem;
  gap: 0.5rem;
}
.bar-name {
  font-weight: 600;
  color: #1E293B;
}
.bar-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.76rem;
  font-weight: 600;
  color: #475569;
  white-space: nowrap;
}
.bar-track {
  height: 8px;
  background: #EEF2F7;
  border-radius: 999px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  border-radius: 999px;
}

/* Entity cards grid (groups, subjects, rooms) */
.entity-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(275px, 1fr));
  gap: 0.9rem;
  margin-bottom: 1rem;
}
.entity-card {
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  padding: 1rem 1.1rem;
  box-shadow: var(--shadow-sm);
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.entity-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-hover);
}
.chip {
  display: inline-block;
  font-size: 0.69rem;
  font-weight: 600;
  padding: 0.16rem 0.52rem;
  border-radius: 999px;
  background: #F1F5F9;
  color: #334155;
  border: 1px solid #E2E8F0;
  margin: 0.12rem 0.22rem 0.12rem 0;
}
.chip.mono {
  font-family: 'JetBrains Mono', monospace;
}
.chip.lab {
  background: #F0FDFA;
  color: #0F766E;
  border-color: #99F6E4;
}
.chip.lec {
  background: #EEF2FF;
  color: #3730A3;
  border-color: #C7D2FE;
}

/* Subject & Lab Card Containers with Native Delete Action */
.sub-card-accent {
  height: 3.5px;
  border-radius: 999px;
  margin: -0.3rem 0 0.65rem 0;
}
.sub-card-divider {
  border-top: 1px solid #F1F5F9;
  margin: 0.6rem 0 0.45rem 0;
}
.sub-card-foot-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  color: #64748B;
  padding-top: 0.35rem;
}

/* Subtle Destructive Delete Button inside Subject Cards */
[class*="st-key-del_sub_"] button {
  background: #FFF1F2 !important;
  color: #BE123C !important;
  border: 1px solid #FECDD3 !important;
  border-radius: 9px !important;
  padding: 0.28rem 0.72rem !important;
  min-height: 2.05rem !important;
  font-size: 0.78rem !important;
  font-weight: 600 !important;
  box-shadow: none !important;
  transition: all 0.15s ease !important;
}
[class*="st-key-del_sub_"] button:hover {
  background: #FFE4E6 !important;
  border-color: #FB7185 !important;
  color: #9F1239 !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 3px 10px rgba(225, 29, 72, 0.14) !important;
}
[class*="st-key-del_sub_"] button svg {
  color: #BE123C !important;
  fill: #BE123C !important;
}

/* Primary Destructive Confirm Delete Button inside Dialog */
[class*="st-key-confirm_delete_subject_btn"] button {
  background: linear-gradient(135deg, #E11D48 0%, #BE123C 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 700 !important;
  box-shadow: 0 4px 12px rgba(225, 29, 72, 0.28) !important;
}
[class*="st-key-confirm_delete_subject_btn"] button:hover {
  filter: brightness(1.06) !important;
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 16px rgba(225, 29, 72, 0.36) !important;
}

/* Undo Last Deletion Bar & Empty State Card */
.undo-banner {
  background: #F8FAFC;
  border: 1px solid #CBD5E1;
  border-left: 4px solid #4F46E5;
  border-radius: 12px;
  padding: 0.65rem 0.95rem;
  font-size: 0.83rem;
  color: #1E293B;
}
.empty-state-card {
  background: #FFFFFF;
  border: 1.5px dashed #CBD5E1;
  border-radius: 16px;
  padding: 2.1rem 1.5rem;
  text-align: center;
  margin-bottom: 1rem;
  box-shadow: var(--shadow-sm);
}
.delete-confirm-box {
  background: #FFF1F2;
  border: 1px solid #FECDD3;
  border-left: 4px solid #E11D48;
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin: 0.65rem 0 0.85rem 0;
  font-size: 0.85rem;
  color: #334155;
  line-height: 1.6;
}
.outdated-banner {
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  border-left: 4px solid #D97706;
  border-radius: 14px;
  padding: 0.95rem 1.15rem;
  margin-bottom: 1rem;
  color: #78350F;
}

/* Health Check Banner */
.health-banner {
  border-radius: 14px;
  padding: 0.95rem 1.2rem;
  display: flex;
  align-items: center;
  gap: 0.85rem;
  margin-bottom: 1.15rem;
  border: 1px solid;
}
.health-banner.ok {
  background: #F0FDF4;
  border-color: #BBF7D0;
  color: #14532D;
}
.health-banner.err {
  background: #FFF1F2;
  border-color: #FECDD3;
  color: #881337;
}
.health-dot {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-weight: 800;
  font-size: 1rem;
  flex-shrink: 0;
}
.health-banner.ok .health-dot { background: #22C55E; color: #FFFFFF; }
.health-banner.err .health-dot { background: #E11D48; color: #FFFFFF; }

/* Dual Algorithm Strip */
.algo-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.9rem;
  margin-top: 0.5rem;
}
@media (max-width: 820px) {
  .algo-grid { grid-template-columns: 1fr; }
}
.algo-card {
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-top: 3px solid var(--accent);
  border-radius: 14px;
  padding: 1rem 1.2rem;
  box-shadow: var(--shadow-sm);
}
.algo-card.teal { border-top-color: #0D9488; }

/* Matrix / Heatmap Tables */
.matrix-wrap {
  overflow-x: auto;
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  box-shadow: var(--shadow-card);
  margin-bottom: 1rem;
}
.matrix-tbl {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.81rem;
}
.matrix-tbl th {
  background: #F8FAFC;
  color: #334155;
  font-weight: 700;
  text-transform: uppercase;
  font-size: 0.7rem;
  letter-spacing: 0.055em;
  padding: 0.68rem 0.75rem;
  border-bottom: 1px solid #E2E8F0;
  text-align: center;
  white-space: nowrap;
}
.matrix-tbl th.left { text-align: left; }
.matrix-tbl td {
  padding: 0.55rem 0.65rem;
  border-bottom: 1px solid #F1F5F9;
  text-align: center;
  vertical-align: middle;
}
.matrix-tbl td.left {
  text-align: left;
  font-weight: 600;
  color: #0F172A;
  white-space: nowrap;
}
.matrix-tbl tr:last-child td { border-bottom: none; }
.avail-yes {
  display: inline-block;
  width: 26px;
  height: 24px;
  line-height: 24px;
  border-radius: 7px;
  background: #DCFCE7;
  color: #166534;
  font-weight: 700;
  font-size: 0.78rem;
}
.avail-no {
  display: inline-block;
  width: 26px;
  height: 24px;
  line-height: 24px;
  border-radius: 7px;
  background: #F1F5F9;
  color: #94A3B8;
  font-weight: 600;
}

/* ==================== COLOR-CODED WEEKLY TIMETABLE GRID ==================== */
.tt-wrap {
  overflow-x: auto;
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 16px;
  box-shadow: var(--shadow-card);
  margin: 0.5rem 0 1.25rem 0;
}
.tt-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  min-width: 720px;
}
.tt-table thead th {
  background: #0F172A;
  color: #F8FAFC;
  font-size: 0.76rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 0.82rem 0.9rem;
  text-align: left;
  border-right: 1px solid rgba(148, 163, 184, 0.15);
}
.tt-table thead th:last-child { border-right: none; }
.tt-table thead th.tt-time-col {
  width: 155px;
  background: #1E293B;
}
.tt-table tbody td {
  padding: 0.55rem;
  vertical-align: top;
  border-bottom: 1px solid #E2E8F0;
  border-right: 1px solid #EEF2F7;
  background: #FFFFFF;
}
.tt-table tbody tr:last-child td { border-bottom: none; }
.tt-table tbody td:last-child { border-right: none; }
.tt-time-cell {
  background: #F8FAFC !important;
  vertical-align: middle !important;
  padding: 0.75rem 0.85rem !important;
  border-right: 1px solid #E2E8F0 !important;
}
.tt-period-num {
  font-size: 0.84rem;
  font-weight: 800;
  color: #0F172A;
}
.tt-period-range {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #64748B;
  margin-top: 2px;
}
.tt-tod-tag {
  display: inline-block;
  font-size: 0.63rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  padding: 0.1rem 0.42rem;
  border-radius: 999px;
  margin-top: 4px;
  background: #E2E8F0;
  color: #475569;
}
.tt-tod-tag.morning { background: #E0F2FE; color: #0369A1; }
.tt-tod-tag.midday { background: #FEF3C7; color: #92400E; }
.tt-tod-tag.afternoon { background: #EDE9FE; color: #6D28D9; }

.tt-free {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 76px;
  border: 1.5px dashed #E2E8F0;
  border-radius: 10px;
  color: #94A3B8;
  font-size: 0.76rem;
  font-weight: 500;
  background: #FAFCFF;
}
.tt-event {
  border-radius: 10px;
  padding: 0.58rem 0.68rem;
  border-left: 4px solid;
  margin-bottom: 0.4rem;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.tt-event:last-child { margin-bottom: 0; }
.tt-event-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.3rem;
  flex-wrap: wrap;
  margin-bottom: 0.22rem;
}
.tt-sub-code {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  font-weight: 700;
  padding: 0.08rem 0.38rem;
  border-radius: 5px;
}
.tt-lab-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.63rem;
  font-weight: 700;
  padding: 0.08rem 0.36rem;
  border-radius: 5px;
  background: #0F766E;
  color: #FFFFFF;
}
.tt-score-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.64rem;
  font-weight: 700;
  padding: 0.09rem 0.38rem;
  border-radius: 999px;
}
.tt-sub-name {
  font-size: 0.82rem;
  font-weight: 700;
  line-height: 1.25;
  margin-bottom: 0.24rem;
}
.tt-meta {
  font-size: 0.72rem;
  line-height: 1.38;
  opacity: 0.92;
}

/* CPT heatbar table */
.cpt-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.81rem;
}
.cpt-table th {
  background: #F8FAFC;
  color: #334155;
  font-size: 0.71rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.045em;
  padding: 0.64rem 0.8rem;
  text-align: left;
  border-bottom: 1px solid #E2E8F0;
}
.cpt-table td {
  padding: 0.48rem 0.8rem;
  border-bottom: 1px solid #F1F5F9;
  color: #1E293B;
}
.cpt-table tr:last-child td { border-bottom: none; }
.cpt-prob-cell {
  display: flex;
  align-items: center;
  gap: 0.55rem;
}
.cpt-bar-bg {
  flex: 1;
  min-width: 72px;
  height: 7px;
  border-radius: 999px;
  background: #EEF2F7;
  overflow: hidden;
}
.cpt-bar-fg {
  height: 100%;
  border-radius: 999px;
}
.cpt-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.77rem;
  font-weight: 600;
  min-width: 40px;
  text-align: right;
}

/* Comparison Banner */
.cmp-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.75rem 0 1rem 0;
}
@media (max-width: 820px) {
  .cmp-grid { grid-template-columns: 1fr; }
}
.cmp-card {
  background: #FFFFFF;
  border: 1px solid var(--border-subtle);
  border-radius: 14px;
  padding: 1rem 1.15rem;
  box-shadow: var(--shadow-sm);
}
.cmp-card.winner {
  background: linear-gradient(135deg, #F0FDFA 0%, #EEF2FF 100%);
  border-color: #5EEAD4;
}

/* Gauge readout box */
.bbn-result-box {
  background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
  color: #FFFFFF;
  border-radius: 15px;
  padding: 1.25rem 1.4rem;
  text-align: center;
  box-shadow: 0 10px 26px -12px rgba(15, 23, 42, 0.4);
}
.bbn-big-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 2.35rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.1;
  margin: 0.25rem 0;
}
</style>
"""
    _html(css)


# ============================================================================
# Reusable Visual Components
# ============================================================================

def _render_bbn_svg_diagram() -> None:
    """Renders a crisp, publication-grade vector SVG DAG diagram of the BBN."""
    svg = """
<div class="ui-card" style="padding: 1rem 1.15rem; overflow-x: auto;">
<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.65rem;">
<div>
<div class="ui-card-title" style="margin:0;">Directed Acyclic Graph (DAG) — 7 Nodes · 6 Edges</div>
<div style="font-size:0.78rem; color:#64748B;">Conditional independence factorizes 54 evidence states into 25 compact CPT rows.</div>
</div>
<div style="display:flex; gap:0.55rem; font-size:0.72rem; font-weight:600;">
<span style="padding:0.18rem 0.55rem; border-radius:999px; background:#EEF2FF; color:#3730A3; border:1px solid #C7D2FE;">Evidence (4)</span>
<span style="padding:0.18rem 0.55rem; border-radius:999px; background:#FFFBEB; color:#92400E; border:1px solid #FDE68A;">Hidden (2)</span>
<span style="padding:0.18rem 0.55rem; border-radius:999px; background:#F0FDFA; color:#0F766E; border:1px solid #99F6E4;">Output (1)</span>
</div>
</div>
<svg viewBox="0 0 920 340" width="100%" style="max-width:920px; display:block; margin:0 auto;" xmlns="http://www.w3.org/2000/svg">
<rect x="12" y="10" width="262" height="318" rx="14" fill="#F8FAFF" stroke="#E0E7FF" stroke-dasharray="5 4"/>
<text x="143" y="31" text-anchor="middle" font-size="10.5" font-weight="700" fill="#4F46E5" letter-spacing="1">EVIDENCE LAYER (INPUTS)</text>

<rect x="334" y="10" width="246" height="318" rx="14" fill="#FFFCF2" stroke="#FDE68A" stroke-dasharray="5 4"/>
<text x="457" y="31" text-anchor="middle" font-size="10.5" font-weight="700" fill="#B45309" letter-spacing="1">HIDDEN COMFORT LAYER</text>

<rect x="642" y="10" width="266" height="318" rx="14" fill="#F2FDFB" stroke="#99F6E4" stroke-dasharray="5 4"/>
<text x="775" y="31" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0F766E" letter-spacing="1">OUTPUT SCORE LAYER</text>

<path d="M 254 78 C 300 78, 305 112, 349 115" fill="none" stroke="#6366F1" stroke-width="2.1"/>
<polygon points="355,116 346,110 346,121" fill="#6366F1"/>
<path d="M 254 146 C 296 146, 308 128, 349 128" fill="none" stroke="#6366F1" stroke-width="2.1"/>
<polygon points="355,128 346,123 346,133" fill="#6366F1"/>
<path d="M 254 214 C 302 214, 308 144, 349 141" fill="none" stroke="#6366F1" stroke-width="2.1"/>
<polygon points="355,140 346,135 346,146" fill="#6366F1"/>
<path d="M 254 282 C 302 282, 308 250, 349 250" fill="none" stroke="#6366F1" stroke-width="2.1"/>
<polygon points="355,250 346,245 346,255" fill="#6366F1"/>

<path d="M 558 128 C 606 128, 610 165, 657 169" fill="none" stroke="#0D9488" stroke-width="2.3"/>
<polygon points="663,170 654,164 654,175" fill="#0D9488"/>
<path d="M 558 250 C 606 250, 610 192, 657 188" fill="none" stroke="#0D9488" stroke-width="2.3"/>
<polygon points="663,187 654,182 654,193" fill="#0D9488"/>

<rect x="34" y="53" width="222" height="56" rx="11" fill="#E0E7FF" opacity="0.55"/>
<rect x="32" y="50" width="222" height="56" rx="11" fill="#FFFFFF" stroke="#6366F1" stroke-width="1.6"/>
<text x="48" y="73" font-size="13.5" font-weight="700" fill="#1E1B4B">TimeOfDay</text>
<text x="48" y="92" font-size="10.5" fill="#4338CA">morning (1–2) · midday (3) · aft (4+)</text>

<rect x="34" y="121" width="222" height="56" rx="11" fill="#E0E7FF" opacity="0.55"/>
<rect x="32" y="118" width="222" height="56" rx="11" fill="#FFFFFF" stroke="#6366F1" stroke-width="1.6"/>
<text x="48" y="141" font-size="13.5" font-weight="700" fill="#1E1B4B">SessionType</text>
<text x="48" y="160" font-size="10.5" fill="#4338CA">lecture · lab (multi-period averaged)</text>

<rect x="34" y="189" width="222" height="56" rx="11" fill="#E0E7FF" opacity="0.55"/>
<rect x="32" y="186" width="222" height="56" rx="11" fill="#FFFFFF" stroke="#6366F1" stroke-width="1.6"/>
<text x="48" y="209" font-size="13.5" font-weight="700" fill="#1E1B4B">GroupLoad</text>
<text x="48" y="228" font-size="10.5" fill="#4338CA">light (0–1) · medium (2) · heavy (3+)</text>

<rect x="34" y="257" width="222" height="56" rx="11" fill="#E0E7FF" opacity="0.55"/>
<rect x="32" y="254" width="222" height="56" rx="11" fill="#FFFFFF" stroke="#6366F1" stroke-width="1.6"/>
<text x="48" y="277" font-size="13.5" font-weight="700" fill="#1E1B4B">FacultyLoad</text>
<text x="48" y="296" font-size="10.5" fill="#4338CA">light (0–1) · medium (2) · heavy (3+)</text>

<rect x="358" y="95" width="202" height="72" rx="12" fill="#FDE68A" opacity="0.45"/>
<rect x="356" y="92" width="202" height="72" rx="12" fill="#FFFFFF" stroke="#D97706" stroke-width="1.8"/>
<text x="457" y="118" text-anchor="middle" font-size="14" font-weight="800" fill="#78350F">StudentComfort</text>
<text x="457" y="136" text-anchor="middle" font-size="10.5" fill="#B45309">States: high | low</text>
<text x="457" y="152" text-anchor="middle" font-size="9.5" fill="#92400E">CPT: 18 rows (3×2×3)</text>

<rect x="358" y="217" width="202" height="72" rx="12" fill="#FDE68A" opacity="0.45"/>
<rect x="356" y="214" width="202" height="72" rx="12" fill="#FFFFFF" stroke="#D97706" stroke-width="1.8"/>
<text x="457" y="240" text-anchor="middle" font-size="14" font-weight="800" fill="#78350F">FacultyComfort</text>
<text x="457" y="258" text-anchor="middle" font-size="10.5" fill="#B45309">States: high | low</text>
<text x="457" y="274" text-anchor="middle" font-size="9.5" fill="#92400E">CPT: 3 rows</text>

<rect x="667" y="136" width="224" height="92" rx="14" fill="#0F172A" opacity="0.16"/>
<rect x="664" y="132" width="224" height="92" rx="14" fill="#0F172A" stroke="#0D9488" stroke-width="2.2"/>
<text x="776" y="160" text-anchor="middle" font-size="15.5" font-weight="800" fill="#FFFFFF">SlotQuality</text>
<text x="776" y="181" text-anchor="middle" font-size="11" fill="#5EEAD4">States: good | poor</text>
<text x="776" y="200" text-anchor="middle" font-size="10" fill="#CBD5E1">P(good | evidence) ∈ [0, 1]</text>
<text x="776" y="214" text-anchor="middle" font-size="9" fill="#94A3B8">CPT: 4 rows (2×2)</text>
</svg>
</div>
"""
    _html(svg)


def _render_heatbar_table(
    headers: List[str],
    rows_html: List[str],
) -> None:
    th_cells = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join(rows_html)
    _html(f'<div class="matrix-wrap"><table class="cpt-table"><thead><tr>{th_cells}</tr></thead><tbody>{body}</tbody></table></div>')


def _prob_cell(prob: float, color: str) -> str:
    pct = max(0.0, min(100.0, prob * 100.0))
    return (
        f'<td><div class="cpt-prob-cell">'
        f'<div class="cpt-bar-bg"><div class="cpt-bar-fg" style="width:{pct:.1f}%; background:{color};"></div></div>'
        f'<span class="cpt-num">{prob:.2f}</span>'
        f'</div></td>'
    )


def _render_visual_timetable_grid(
    timetable: Sequence[Any],
    slots: Sequence[Dict[str, Any]],
    bbn_details: Dict[str, Dict[str, Any]],
    filter_by: str = "group",
    filter_value: Optional[str] = None,
) -> None:
    """Renders a sleek, color-coded HTML weekly timetable grid with lab pills and BBN score badges."""
    if not slots:
        st.info("No time slots available to render.")
        return

    days = _sort_days([str(s.get("day") or "").strip() for s in slots if s.get("day")])
    slot_by_id: Dict[str, Dict[str, Any]] = {}
    period_ranges: Dict[int, str] = {}

    for s in sorted(slots, key=lambda x: int(x.get("period", 1))):
        sid = str(s.get("id") or s.get("slot_id") or "").strip()
        period = int(s.get("period", 1))
        start = str(s.get("start") or "").strip()
        end = str(s.get("end") or "").strip()
        tr = str(s.get("time_range") or (f"{start}–{end}" if start and end else "")).strip()
        slot_by_id[sid] = s
        if period not in period_ranges:
            period_ranges[period] = tr

    ordered_periods = sorted(period_ranges.keys())
    cell_events: Dict[Tuple[str, int], List[str]] = {
        (d, p): [] for d in days for p in ordered_periods
    }

    for idx_e, entry in enumerate(timetable):
        task_id = str(_extract_field(entry, "task_id", "id", default=f"SESSION_{idx_e + 1}")).strip()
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
        bg, border, title_ink, meta_ink, pill_bg = _subject_colors(sub_id)

        score_val = bbn_details.get(task_id, {}).get("bbn_score")
        score_pill = ""
        if score_val is not None:
            sb_bg, sb_ink, _ = _score_badge_style(float(score_val))
            score_pill = f'<span class="tt-score-pill" style="background:{sb_bg}; color:{sb_ink};">BBN {float(score_val):.2f}</span>'

        for s_idx, sid in enumerate(spanned_slot_ids):
            meta = slot_by_id.get(str(sid).strip())
            if not meta:
                continue
            day = str(meta.get("day") or "").strip()
            period = int(meta.get("period", 1))
            if (day, period) not in cell_events:
                continue

            lab_pill = ""
            if is_lab and total_span > 1:
                lab_pill = f'<span class="tt-lab-pill">LAB {s_idx + 1}/{total_span}</span>'
            elif is_lab:
                lab_pill = '<span class="tt-lab-pill">LAB</span>'

            if filter_by == "group":
                detail_line = f"{_esc(fac_name)}<br/>{_esc(room_name)}"
            elif filter_by == "faculty":
                detail_line = f"Group: <strong>{_esc(grp_id)}</strong><br/>{_esc(room_name)}"
            elif filter_by == "room":
                detail_line = f"Group: <strong>{_esc(grp_id)}</strong><br/>{_esc(fac_name)}"
            else:
                detail_line = f"<strong>{_esc(grp_id)}</strong> · {_esc(fac_name)}<br/>{_esc(room_name)}"

            card = (
                f'<div class="tt-event" style="background:{bg}; border-left-color:{border};">'
                f'<div class="tt-event-head">'
                f'<div style="display:flex; gap:0.25rem; align-items:center; flex-wrap:wrap;">'
                f'<span class="tt-sub-code" style="background:{pill_bg}; color:{meta_ink};">{_esc(sub_id)}</span>'
                f'{lab_pill}</div>{score_pill}</div>'
                f'<div class="tt-sub-name" style="color:{title_ink};">{_esc(sub_name)}</div>'
                f'<div class="tt-meta" style="color:{meta_ink};">{detail_line}</div>'
                f'</div>'
            )
            cell_events[(day, period)].append(card)

    head_cols = '<th class="tt-time-col">Time Slot</th>' + "".join(
        f"<th>{_esc(d)}</th>" for d in days
    )
    body_rows: List[str] = []
    for p in ordered_periods:
        tod = "morning" if p <= 2 else ("midday" if p == 3 else "afternoon")
        tr_label = period_ranges.get(p, "")
        time_td = (
            f'<td class="tt-time-cell">'
            f'<div class="tt-period-num">Period {p}</div>'
            f'<div class="tt-period-range">{_esc(tr_label)}</div>'
            f'<span class="tt-tod-tag {tod}">{tod}</span>'
            f'</td>'
        )
        day_tds: List[str] = []
        for d in days:
            events = cell_events[(d, p)]
            if events:
                day_tds.append(f"<td>{''.join(events)}</td>")
            else:
                day_tds.append('<td><div class="tt-free">Free</div></td>')
        body_rows.append(f"<tr>{time_td}{''.join(day_tds)}</tr>")

    _html(
        f'<div class="tt-wrap"><table class="tt-table">'
        f'<thead><tr>{head_cols}</tr></thead>'
        f'<tbody>{"".join(body_rows)}</tbody>'
        f'</table></div>'
    )


def _render_cpt_comparison_tables(trained_model: BBNModel, heuristic_model: BBNModel) -> None:
    """Renders Original Heuristic vs. Data-Trained CPT side-by-side tables with deltas and counts."""
    diag = trained_model.metadata.get("learning_diagnostics") or {}
    sc_counts = diag.get("StudentComfort_counts") or {}
    fc_counts = diag.get("FacultyComfort_counts") or {}
    sq_counts = diag.get("SlotQuality_counts") or {}

    t_sc, t_fc, t_sq = st.tabs(
        [
            "StudentComfort Comparison (18 rows)",
            "FacultyComfort Comparison (3 rows)",
            "SlotQuality Comparison (4 rows)",
        ]
    )

    with t_sc:
        rows_h: List[str] = []
        for (t, s, g), h_probs in heuristic_model.student_comfort_cpt.items():
            tr_probs = trained_model.student_comfort_cpt[(t, s, g)]
            delta = tr_probs["high"] - h_probs["high"]
            sign = "+" if delta >= 0 else ""
            d_color = "#059669" if abs(delta) < 0.05 else ("#0284C7" if delta > 0 else "#D97706")
            cnt = sc_counts.get(f"{t}|{s}|{g}", {})
            cnt_str = f"{cnt.get('high', 0)} / {cnt.get('low', 0)}" if cnt else "—"
            s_badge = '<span class="chip lab">lab</span>' if s == "lab" else '<span class="chip lec">lecture</span>'
            rows_h.append(
                f"<tr>"
                f"<td><strong>{_esc(t)}</strong></td>"
                f"<td>{s_badge}</td>"
                f"<td><span class='chip'>{_esc(g)}</span></td>"
                f"<td style='font-family:JetBrains Mono,monospace;'>{h_probs['high']:.4f}</td>"
                f"{_prob_cell(tr_probs['high'], '#0D9488')}"
                f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:{d_color};'>{sign}{delta:.4f}</td>"
                f"<td style='font-family:JetBrains Mono,monospace; font-size:0.75rem; color:#64748B;'>{cnt_str}</td>"
                f"</tr>"
            )
        _render_heatbar_table(
            ["TimeOfDay", "SessionType", "GroupLoad", "Heuristic P(high)", "Trained P(high)", "Delta (Tr − He)", "Train Counts (H/L)"],
            rows_h,
        )

    with t_fc:
        rows_h = []
        for fl, h_probs in heuristic_model.faculty_comfort_cpt.items():
            tr_probs = trained_model.faculty_comfort_cpt[fl]
            delta = tr_probs["high"] - h_probs["high"]
            sign = "+" if delta >= 0 else ""
            d_color = "#059669" if abs(delta) < 0.05 else ("#0284C7" if delta > 0 else "#D97706")
            cnt = fc_counts.get(fl, {})
            cnt_str = f"{cnt.get('high', 0)} / {cnt.get('low', 0)}" if cnt else "—"
            rows_h.append(
                f"<tr>"
                f"<td><span class='chip'>{_esc(fl)}</span></td>"
                f"<td style='font-family:JetBrains Mono,monospace;'>{h_probs['high']:.4f}</td>"
                f"{_prob_cell(tr_probs['high'], '#4F46E5')}"
                f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:{d_color};'>{sign}{delta:.4f}</td>"
                f"<td style='font-family:JetBrains Mono,monospace; font-size:0.75rem; color:#64748B;'>{cnt_str}</td>"
                f"</tr>"
            )
        _render_heatbar_table(
            ["FacultyLoad", "Heuristic P(high)", "Trained P(high)", "Delta (Tr − He)", "Train Counts (H/L)"],
            rows_h,
        )

    with t_sq:
        rows_h = []
        for (sc, fc), h_probs in heuristic_model.slot_quality_cpt.items():
            tr_probs = trained_model.slot_quality_cpt[(sc, fc)]
            delta = tr_probs["good"] - h_probs["good"]
            sign = "+" if delta >= 0 else ""
            d_color = "#059669" if abs(delta) < 0.05 else ("#0284C7" if delta > 0 else "#D97706")
            cnt = sq_counts.get(f"{sc}|{fc}", {})
            cnt_str = f"{cnt.get('good', 0)} / {cnt.get('poor', 0)}" if cnt else "—"
            rows_h.append(
                f"<tr>"
                f"<td><span class='chip'>{_esc(sc)}</span></td>"
                f"<td><span class='chip'>{_esc(fc)}</span></td>"
                f"<td style='font-family:JetBrains Mono,monospace;'>{h_probs['good']:.4f}</td>"
                f"{_prob_cell(tr_probs['good'], '#059669')}"
                f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:{d_color};'>{sign}{delta:.4f}</td>"
                f"<td style='font-family:JetBrains Mono,monospace; font-size:0.75rem; color:#64748B;'>{cnt_str}</td>"
                f"</tr>"
            )
        _render_heatbar_table(
            ["StudentComfort", "FacultyComfort", "Heuristic P(good)", "Trained P(good)", "Delta (Tr − He)", "Train Counts (G/P)"],
            rows_h,
        )


def _render_bbn_network_and_cpts(
    show_calculator: bool = False,
    preferred_model_source: str = BBN_MODE_TRAINED,
) -> None:
    """Renders the SVG DAG, optional live What-If calculator (Original vs Trained), node table, and CPTs."""
    trained_ok, trained_model, trained_err = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
    heuristic_model = get_heuristic_bbn()

    if trained_ok and trained_model is not None:
        tr_n = int(trained_model.metadata.get("training_records", 0))
        ds_cls = str(trained_model.metadata.get("dataset_classification", "synthetic")).upper()
        _html(
            f'<div style="background:#F0FDFA; border:1px solid #99F6E4; border-left:4px solid #0D9488; '
            f'border-radius:10px; padding:0.78rem 1rem; margin-bottom:1rem; font-size:0.84rem; color:#134E4A;">'
            f'<strong>Data-Trained BBN Loaded ({_esc(trained_model.model_version)}):</strong> Learned all 25 CPT rows from '
            f'<strong>{tr_n:,}</strong> valid <strong>{ds_cls}</strong> training records via '
            f'{_esc(trained_model.metadata.get("training_algorithm", "Add-Alpha Smoothed MLE"))}. '
            f'Original manually defined heuristic CPTs are preserved alongside for baseline comparison. '
            f'CSP backtracking strictly enforces all hard constraints.</div>'
        )
    else:
        _html(
            f'<div style="background:#FFFBEB; border:1px solid #FDE68A; border-left:4px solid #D97706; '
            f'border-radius:10px; padding:0.78rem 1rem; margin-bottom:1rem; font-size:0.84rem; color:#78350F;">'
            f'<strong>Trained BBN Artifact Not Loaded:</strong> {_esc(trained_err or "Missing trained_bbn.json")}. '
            f'Displaying original heuristic domain assumptions (NOT labeled as trained). '
            f'Run <code>python train_bbn.py</code> to generate the trained model artifact.</div>'
        )

    _render_bbn_svg_diagram()

    if show_calculator:
        st.markdown("#### Interactive BBN Slot Score Calculator *(Live Exact Marginalization)*")
        st.caption(
            "Choose either the Data-Trained BBN or Original Heuristic BBN and adjust the four evidence nodes "
            "to inspect P(SlotQuality = good | evidence), relevant CPT entries, and the 4-term marginalization sum."
        )
        model_opts = (
            ["Data-Trained BBN", "Original Heuristic BBN"]
            if trained_ok
            else ["Original Heuristic BBN"]
        )
        default_idx = 0 if (preferred_model_source == BBN_MODE_TRAINED and trained_ok) else len(model_opts) - 1

        c0, c1, c2, c3, c4 = st.columns([1.35, 1, 1, 1, 1])
        chosen_label = c0.selectbox("BBN Model", model_opts, index=default_idx, key="calc_model_choice")
        tod = c1.selectbox("TimeOfDay", list(TIME_OF_DAY_STATES), index=0, key="calc_tod")
        stype = c2.selectbox("SessionType", list(SESSION_TYPE_STATES), index=0, key="calc_stype")
        gload = c3.selectbox("GroupLoad", list(LOAD_STATES), index=0, key="calc_gload")
        fload = c4.selectbox("FacultyLoad", list(LOAD_STATES), index=0, key="calc_fload")

        calc_model = trained_model if (chosen_label == "Data-Trained BBN" and trained_model is not None) else heuristic_model
        dist = infer_slot_quality_distribution(tod, stype, gload, fload, model=calc_model)
        p_sc = calc_model.student_comfort_cpt[(tod, stype, gload)]
        p_fc = calc_model.faculty_comfort_cpt[fload]
        sb_bg, sb_ink, sb_label = _score_badge_style(dist["good"])

        left_col, right_col = st.columns([1.08, 1.92])
        with left_col:
            pct = dist["good"] * 100.0
            src_tag = "DATA-TRAINED BBN" if calc_model.is_trained else "ORIGINAL HEURISTIC BBN"
            _html(
                f'<div class="bbn-result-box">'
                f'<div style="font-size:0.68rem; font-weight:700; letter-spacing:0.09em; text-transform:uppercase; color:#A5B4FC; margin-bottom:0.2rem;">{src_tag}</div>'
                f'<div style="font-size:0.7rem; font-weight:700; letter-spacing:0.07em; text-transform:uppercase; color:#94A3B8;">P(SlotQuality = good | evidence)</div>'
                f'<div class="bbn-big-num" style="color:#5EEAD4;">{dist["good"]:.4f}</div>'
                f'<div style="margin-bottom:0.75rem;"><span style="background:{sb_bg}; color:{sb_ink}; font-size:0.73rem; font-weight:700; padding:0.18rem 0.65rem; border-radius:999px;">{pct:.1f}% · {sb_label} Quality</span></div>'
                f'<div style="height:8px; background:rgba(255,255,255,0.12); border-radius:999px; overflow:hidden; margin-bottom:0.8rem;">'
                f'<div style="width:{pct:.1f}%; height:100%; background:linear-gradient(90deg, #6366F1, #14B8A6); border-radius:999px;"></div></div>'
                f'<div style="display:flex; justify-content:space-between; font-size:0.76rem; color:#CBD5E1; border-top:1px solid rgba(255,255,255,0.1); padding-top:0.6rem;">'
                f'<span>P(poor): <strong>{dist["poor"]:.4f}</strong></span>'
                f'<span>SC high: <strong>{p_sc["high"]:.4f}</strong></span>'
                f'<span>FC high: <strong>{p_fc["high"]:.4f}</strong></span>'
                f'</div></div>'
            )

        with right_col:
            term_rows: List[str] = []
            running_total = 0.0
            for sc in COMFORT_STATES:
                for fc in COMFORT_STATES:
                    p_sq = calc_model.slot_quality_cpt[(sc, fc)]["good"]
                    contrib = p_sq * p_sc[sc] * p_fc[fc]
                    running_total += contrib
                    term_rows.append(
                        f"<tr>"
                        f"<td><span class='chip'>{sc}</span></td>"
                        f"<td><span class='chip'>{fc}</span></td>"
                        f"<td style='font-family:JetBrains Mono,monospace;'>{p_sq:.4f}</td>"
                        f"<td style='font-family:JetBrains Mono,monospace;'>{p_sc[sc]:.4f}</td>"
                        f"<td style='font-family:JetBrains Mono,monospace;'>{p_fc[fc]:.4f}</td>"
                        f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:#0F766E;'>{contrib:.4f}</td>"
                        f"</tr>"
                    )
            term_rows.append(
                f"<tr style='background:#F0FDFA; font-weight:800;'>"
                f"<td colspan='5' style='text-align:right; color:#134E4A;'>Sum over all 4 hidden states = P(SlotQuality = good | evidence)</td>"
                f"<td style='font-family:JetBrains Mono,monospace; color:#0F766E;'>{running_total:.4f}</td>"
                f"</tr>"
            )
            _render_heatbar_table(
                ["StudentComfort", "FacultyComfort", "P(good|sc,fc)", "P(sc|t,s,g)", "P(fc|f)", "Term Product"],
                term_rows,
            )
            st.caption(
                "Marginalization: During scheduling, StudentComfort and FacultyComfort are unobserved hidden variables. "
                "Because they are conditionally independent given the 4 evidence nodes, we multiply P(sc|t,s,g) × P(fc|f) × P(good|sc,fc) "
                "and sum over all 4 combinations {(high,high), (high,low), (low,high), (low,low)}."
            )

    edges_text = " · ".join(f"{src} → {dst}" for src, dst in BBN_EDGES)
    st.markdown("#### Node Specification & Dependencies")
    st.caption(f"Directed Edges: {edges_text}")
    st.dataframe(build_bbn_structure_dataframe(), hide_index=True, **_full_width_kwargs())

    st.markdown("#### Conditional Probability Tables (CPTs)")
    display_model = (
        trained_model
        if (preferred_model_source == BBN_MODE_TRAINED and trained_ok and trained_model is not None)
        else heuristic_model
    )
    if trained_ok and trained_model is not None:
        cpt_view = st.radio(
            "CPT Display Mode:",
            options=["Original vs. Trained Comparison", "Data-Trained CPTs", "Original Heuristic CPTs"],
            horizontal=True,
            key=f"cpt_view_{'calc' if show_calculator else 'res'}",
        )
        if cpt_view == "Original vs. Trained Comparison":
            _render_cpt_comparison_tables(trained_model, heuristic_model)
            return
        display_model = trained_model if cpt_view == "Data-Trained CPTs" else heuristic_model

    tab_sc, tab_fc, tab_sq = st.tabs(
        [
            "StudentComfort (18 rows)",
            "FacultyComfort (3 rows)",
            "SlotQuality (4 rows)",
        ]
    )
    cpts = build_bbn_cpt_dataframes(model=display_model)

    with tab_sc:
        sc_rows_html = []
        for (t, s, g), probs in display_model.student_comfort_cpt.items():
            s_badge = '<span class="chip lab">lab</span>' if s == "lab" else '<span class="chip lec">lecture</span>'
            sc_rows_html.append(
                f"<tr>"
                f"<td><strong>{_esc(t)}</strong></td>"
                f"<td>{s_badge}</td>"
                f"<td><span class='chip'>{_esc(g)}</span></td>"
                f"{_prob_cell(probs['high'], '#0D9488')}"
                f"{_prob_cell(probs['low'], '#94A3B8')}"
                f"</tr>"
            )
        _render_heatbar_table(
            ["TimeOfDay", "SessionType", "GroupLoad", "P(StudentComfort = high)", "P(StudentComfort = low)"],
            sc_rows_html,
        )
        with st.expander("Raw StudentComfort DataFrame", expanded=False):
            st.dataframe(cpts["StudentComfort"], hide_index=True, **_full_width_kwargs())

    with tab_fc:
        fc_rows_html = []
        for fl, probs in display_model.faculty_comfort_cpt.items():
            fc_rows_html.append(
                f"<tr>"
                f"<td><span class='chip'>{_esc(fl)}</span></td>"
                f"{_prob_cell(probs['high'], '#4F46E5')}"
                f"{_prob_cell(probs['low'], '#94A3B8')}"
                f"</tr>"
            )
        _render_heatbar_table(
            ["FacultyLoad", "P(FacultyComfort = high)", "P(FacultyComfort = low)"],
            fc_rows_html,
        )
        with st.expander("Raw FacultyComfort DataFrame", expanded=False):
            st.dataframe(cpts["FacultyComfort"], hide_index=True, **_full_width_kwargs())

    with tab_sq:
        sq_rows_html = []
        for (sc, fc), probs in display_model.slot_quality_cpt.items():
            sq_rows_html.append(
                f"<tr>"
                f"<td><span class='chip'>{_esc(sc)}</span></td>"
                f"<td><span class='chip'>{_esc(fc)}</span></td>"
                f"{_prob_cell(probs['good'], '#059669')}"
                f"{_prob_cell(probs['poor'], '#E11D48')}"
                f"</tr>"
            )
        _render_heatbar_table(
            ["StudentComfort", "FacultyComfort", "P(SlotQuality = good)", "P(SlotQuality = poor)"],
            sq_rows_html,
        )
        with st.expander("Raw SlotQuality DataFrame", expanded=False):
            st.dataframe(cpts["SlotQuality"], hide_index=True, **_full_width_kwargs())


def _render_bbn_training_and_evaluation(manager: TimetableSessionStateManager) -> None:
    """Dedicated dashboard for Dataset Overview, BBN Training Info, CPT Comparison, and Held-Out Evaluation."""
    _html(
        '<div class="section-heading">'
        '<h2>BBN Model Training & Evaluation</h2>'
        '<span>Dataset provenance, ≥10,000-record CPT parameter learning, calibration, and held-out test metrics</span>'
        '</div>'
    )

    ds_meta = _load_json_artifact_safe(DEFAULT_DATASET_META_PATH)
    tr_meta = _load_json_artifact_safe(DEFAULT_TRAINING_METADATA_PATH)
    ev_meta = _load_json_artifact_safe(DEFAULT_EVALUATION_METRICS_PATH)
    trained_ok, trained_model, trained_err = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
    heuristic_model = get_heuristic_bbn()

    if not trained_ok or trained_model is None:
        st.error(
            f"**Trained BBN Artifact Unavailable:** {trained_err}\n\n"
            "Run `python scripts/generate_training_data.py` followed by `python train_bbn.py` to train "
            "and save the model artifact. Heuristic probabilities are NOT displayed as trained results."
        )

    tab_ds, tab_tr, tab_ev = st.tabs(
        [
            "Dataset Overview",
            "Model Training & CPTs",
            "Held-Out Evaluation Dashboard",
        ]
    )

    # --- TAB 1: DATASET OVERVIEW ---
    with tab_ds:
        if ds_meta is None:
            st.warning("Dataset metadata (`data/dataset_metadata.json`) not found. Run `python scripts/generate_training_data.py`.")
        else:
            is_syn = str(ds_meta.get("dataset_classification", "")).lower() == "synthetic"
            if is_syn:
                _html(
                    '<div style="background:#FFFBEB; border:1px solid #FDE68A; border-left:4px solid #D97706; '
                    'border-radius:12px; padding:0.85rem 1.05rem; margin-bottom:1rem; font-size:0.84rem; color:#78350F;">'
                    '<strong>Synthetic Dataset Provenance Notice:</strong> This dataset is <strong>SYNTHETIC</strong> '
                    '(reproducibly simulated scheduling preference observations, NOT real-world college survey data). '
                    'Public timetabling benchmarks (ITC 2019, ITC 2007, XHSTT, UniTime/Purdue) lack observed '
                    '<code>StudentComfort</code>, <code>FacultyComfort</code>, and <code>SlotQuality</code> labels. '
                    'Synthetic training demonstrates BBN parameter learning mechanics and requires professor approval for academic credit.</div>'
                )
            else:
                _html(
                    '<div class="health-banner ok"><div class="health-dot">✓</div>'
                    '<div><div style="font-weight:700;">Real-World Dataset Loaded</div>'
                    f'<div style="font-size:0.82rem;">{_esc(ds_meta.get("dataset_name", ""))}</div></div></div>'
                )

            rc = ds_meta.get("record_counts") or {}
            _html(
                f'<div class="kpi-grid-4">'
                f'<div class="kpi-card highlight-indigo"><div class="kpi-label">Total Valid Records</div>'
                f'<div class="kpi-value mono">{int(rc.get("total", 0)):,}</div>'
                f'<div class="kpi-sub">{_esc(ds_meta.get("dataset_classification", "unknown")).capitalize()} dataset</div></div>'
                f'<div class="kpi-card highlight-teal"><div class="kpi-label">Training Partition</div>'
                f'<div class="kpi-value mono" style="color:#0F766E;">{int(rc.get("training", 0)):,}</div>'
                f'<div class="kpi-sub">≥10,000 minimum enforced</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Validation Partition</div>'
                f'<div class="kpi-value mono">{int(rc.get("validation", 0)):,}</div>'
                f'<div class="kpi-sub">Threshold & model selection</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Testing Partition</div>'
                f'<div class="kpi-value mono">{int(rc.get("testing", 0)):,}</div>'
                f'<div class="kpi-sub">Strict held-out evaluation</div></div>'
                f'</div>'
            )

            cov = ds_meta.get("evidence_cell_coverage_in_training") or {}
            meta_rows = [
                ("Dataset Name", str(ds_meta.get("dataset_name", "—"))),
                ("Classification", str(ds_meta.get("dataset_classification", "—")).upper()),
                ("Generator / Source", f"{ds_meta.get('generator_script', '—')} ({ds_meta.get('generator_mode', '—')})"),
                ("License", str(ds_meta.get("license", "—"))),
                ("Split Method", str(ds_meta.get("split_method", "—"))),
                ("Random Seed", str(ds_meta.get("random_seed", "—"))),
                ("Training Evidence Coverage", f"{cov.get('covered', 0)} / {cov.get('total_possible', 54)} combinations"),
                ("Training CSV SHA-256", str((ds_meta.get("checksums_sha256") or {}).get("training", "—"))[:32] + "…"),
            ]
            meta_html = "".join(
                f"<tr><td style='font-weight:700; width:240px;'>{_esc(k)}</td>"
                f"<td style='font-family:JetBrains Mono,monospace; font-size:0.79rem;'>{_esc(v)}</td></tr>"
                for k, v in meta_rows
            )
            _render_heatbar_table(["Metadata Field", "Value"], [meta_html])

            # Attribute definitions
            st.markdown("#### Dataset Attributes & Category Conventions")
            convs = ds_meta.get("category_conventions") or {}
            attr_df = pd.DataFrame(
                [{"Attribute": k, "Valid Categories / Convention": v} for k, v in convs.items()]
            )
            st.dataframe(attr_df, hide_index=True, **_full_width_kwargs())

            # Training variable distributions
            train_dist = (ds_meta.get("distributions") or {}).get("training") or {}
            if train_dist:
                st.markdown("#### Training Partition Class Distributions (10,000 Records)")
                dcol1, dcol2 = st.columns(2)
                dist_items = list(train_dist.items())
                for idx_d, (col_name, state_map) in enumerate(dist_items):
                    tot = max(1, sum(state_map.values()))
                    bars_h = []
                    for st_label, cnt in state_map.items():
                        pct = (cnt / tot) * 100.0
                        bcol = "#0D9488" if st_label in ("good", "high", "morning", "light") else ("#4F46E5" if st_label in ("midday", "medium", "lecture") else "#D97706")
                        bars_h.append(
                            f'<div class="bar-row">'
                            f'<div class="bar-meta"><span class="bar-name">{_esc(st_label)}</span>'
                            f'<span class="bar-val">{cnt:,} ({pct:.1f}%)</span></div>'
                            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%; background:{bcol};"></div></div>'
                            f'</div>'
                        )
                    target_col = dcol1 if idx_d % 2 == 0 else dcol2
                    with target_col:
                        _html(f'<div class="ui-card"><div class="ui-card-title">{_esc(col_name)}</div>{"".join(bars_h)}</div>')

            # Sample preview & downloads
            if DEFAULT_TRAIN_CSV.exists():
                st.markdown("#### Sample Training Data Preview (First 20 Records)")
                preview_df = pd.read_csv(DEFAULT_TRAIN_CSV, nrows=20)
                st.dataframe(preview_df, hide_index=True, **_full_width_kwargs())

                st.markdown("#### Download Processed Dataset Partitions (MIT Synthetic License)")
                dl1, dl2, dl3 = st.columns(3)
                with dl1:
                    st.download_button(
                        "Download Training CSV (10,000 rows)",
                        data=DEFAULT_TRAIN_CSV.read_bytes(),
                        file_name="training_data.csv",
                        mime="text/csv",
                        **_full_width_kwargs(),
                    )
                with dl2:
                    if DEFAULT_VAL_CSV.exists():
                        st.download_button(
                            "Download Validation CSV (2,500 rows)",
                            data=DEFAULT_VAL_CSV.read_bytes(),
                            file_name="validation_data.csv",
                            mime="text/csv",
                            **_full_width_kwargs(),
                        )
                with dl3:
                    if DEFAULT_TEST_CSV.exists():
                        st.download_button(
                            "Download Testing CSV (2,500 rows)",
                            data=DEFAULT_TEST_CSV.read_bytes(),
                            file_name="testing_data.csv",
                            mime="text/csv",
                            **_full_width_kwargs(),
                        )

    # --- TAB 2: MODEL TRAINING INFO & CPT COMPARISON ---
    with tab_tr:
        if tr_meta is None or not trained_ok or trained_model is None:
            st.warning("Training metadata (`models/training_metadata.json`) or trained model artifact is unavailable.")
        else:
            cpt_cnts = tr_meta.get("learned_cpt_rows") or {}
            _html(
                f'<div class="kpi-grid-4">'
                f'<div class="kpi-card highlight-teal"><div class="kpi-label">Training Status</div>'
                f'<div class="kpi-value" style="font-size:1.35rem; color:#0F766E;">{_esc(tr_meta.get("training_status", "TRAINED"))}</div>'
                f'<div class="kpi-sub">Version {_esc(tr_meta.get("model_version", ""))}</div></div>'
                f'<div class="kpi-card highlight-indigo"><div class="kpi-label">Training Records</div>'
                f'<div class="kpi-value mono">{int(tr_meta.get("training_records", 0)):,}</div>'
                f'<div class="kpi-sub">Min required: {int(tr_meta.get("minimum_training_records_enforced", 10000)):,}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Learned CPT Rows</div>'
                f'<div class="kpi-value mono">{int(cpt_cnts.get("total", 25))}</div>'
                f'<div class="kpi-sub">{cpt_cnts.get("StudentComfort", 18)} SC · {cpt_cnts.get("FacultyComfort", 3)} FC · {cpt_cnts.get("SlotQuality", 4)} SQ</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Smoothing Alpha</div>'
                f'<div class="kpi-value mono">{float(tr_meta.get("smoothing_alpha", 1.0)):.2f}</div>'
                f'<div class="kpi-sub">Add-alpha Laplace estimator</div></div>'
                f'</div>'
            )

            tr_rows = [
                ("Training Algorithm", str(tr_meta.get("training_algorithm", "—"))),
                ("Estimator Clarification", str(tr_meta.get("estimator_note", "—"))),
                ("Trained Timestamp (UTC)", str(tr_meta.get("trained_at_utc", "—"))),
                ("Dataset Classification", str(tr_meta.get("dataset_classification", "—")).upper()),
                ("Dataset Origin", str(tr_meta.get("dataset_origin", "—"))),
                ("Random Seed", str(tr_meta.get("random_seed", "—"))),
                ("Evidence Cells Covered", f"{tr_meta.get('evidence_cells_covered_in_training', 0)} / 54"),
            ]
            tr_html = "".join(
                f"<tr><td style='font-weight:700; width:240px;'>{_esc(k)}</td>"
                f"<td style='font-size:0.81rem;'>{_esc(v)}</td></tr>"
                for k, v in tr_rows
            )
            _render_heatbar_table(["Training Parameter", "Recorded Value"], [tr_html])

            st.markdown("#### Original Heuristic vs. Data-Trained CPT Comparison")
            _render_cpt_comparison_tables(trained_model, heuristic_model)

    # --- TAB 3: HELD-OUT EVALUATION DASHBOARD ---
    with tab_ev:
        if ev_meta is None:
            st.warning("Evaluation metrics (`models/evaluation_metrics.json`) not found. Run `python evaluate_bbn.py`.")
        else:
            if ev_meta.get("is_synthetic_evaluation"):
                _html(
                    f'<div style="background:#FFFBEB; border:1px solid #FDE68A; border-left:4px solid #D97706; '
                    f'border-radius:12px; padding:0.82rem 1.05rem; margin-bottom:1rem; font-size:0.84rem; color:#78350F;">'
                    f'<strong>Evaluation Scope Notice:</strong> {_esc(ev_meta.get("evaluation_notice", ""))} '
                    f'Only the 4 evidence inputs ({", ".join(ev_meta.get("inference_inputs_used", []))}) were supplied during test prediction.</div>'
                )

            models_m = ev_meta.get("models") or {}
            tm = models_m.get("trained_bbn") or {}
            hm = models_m.get("heuristic_bbn") or {}
            bm = models_m.get("majority_baseline") or {}

            _html(
                f'<div class="kpi-grid-4">'
                f'<div class="kpi-card highlight-indigo"><div class="kpi-label">Test Accuracy</div>'
                f'<div class="kpi-value mono">{float(tm.get("accuracy", 0.0)):.4f}</div>'
                f'<div class="kpi-sub">Threshold = {float(tm.get("threshold", 0.5)):.2f} · n={int(tm.get("n_samples", 0)):,}</div></div>'
                f'<div class="kpi-card highlight-teal"><div class="kpi-label">F1-Score (good)</div>'
                f'<div class="kpi-value mono" style="color:#0F766E;">{float(tm.get("f1_score", 0.0)):.4f}</div>'
                f'<div class="kpi-sub">Prec {float(tm.get("precision", 0.0)):.4f} · Rec {float(tm.get("recall", 0.0)):.4f}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Brier Score / Log Loss</div>'
                f'<div class="kpi-value mono" style="font-size:1.35rem;">{float(tm.get("brier_score", 0.0)):.4f}</div>'
                f'<div class="kpi-sub">Log Loss: {float(tm.get("log_loss", 0.0)):.4f} (lower is better)</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">ROC-AUC / ECE</div>'
                f'<div class="kpi-value mono" style="font-size:1.35rem;">{float(tm.get("roc_auc", 0.0) or 0.0):.4f}</div>'
                f'<div class="kpi-sub">Calibration ECE: {float(tm.get("ece", 0.0)):.4f}</div></div>'
                f'</div>'
            )

            # Model comparison table
            st.markdown("#### Model Benchmark Comparison (Same Held-Out Test Set)")
            comp_rows_h = []
            for label, mdict in (
                ("Majority-Class Baseline", bm),
                ("Original Heuristic BBN", hm),
                ("Data-Trained BBN (10k rows)", tm),
            ):
                auc_val = f"{float(mdict['roc_auc']):.4f}" if mdict.get("roc_auc") is not None else "N/A"
                hl = " style='background:#F0FDFA; font-weight:700;'" if "Trained" in label else ""
                comp_rows_h.append(
                    f"<tr{hl}>"
                    f"<td>{_esc(label)}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('accuracy', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('precision', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('recall', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('f1_score', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('brier_score', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('log_loss', 0)):.4f}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{auc_val}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{float(mdict.get('ece', 0)):.4f}</td>"
                    f"</tr>"
                )
            _render_heatbar_table(
                ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "Brier ↓", "Log Loss ↓", "ROC-AUC ↑", "ECE ↓"],
                comp_rows_h,
            )

            # Confusion matrix + Validation threshold note
            cm_col, cal_col = st.columns([1.0, 1.55])
            with cm_col:
                cm = tm.get("confusion_matrix") or {}
                st.markdown("#### Confusion Matrix (Trained BBN, τ = 0.50)")
                _html(
                    f'<div class="ui-card">'
                    f'<table class="matrix-tbl">'
                    f'<thead><tr><th class="left">Actual \\ Predicted</th><th>Pred: Good</th><th>Pred: Poor</th></tr></thead>'
                    f'<tbody>'
                    f'<tr><td class="left">Actual: Good</td>'
                    f'<td style="background:#DCFCE7; color:#166534; font-family:JetBrains Mono,monospace; font-weight:800; font-size:1rem;">TP = {cm.get("tp", 0):,}</td>'
                    f'<td style="background:#FEF3C7; color:#92400E; font-family:JetBrains Mono,monospace; font-weight:700;">FN = {cm.get("fn", 0):,}</td></tr>'
                    f'<tr><td class="left">Actual: Poor</td>'
                    f'<td style="background:#FFE4E6; color:#9F1239; font-family:JetBrains Mono,monospace; font-weight:700;">FP = {cm.get("fp", 0):,}</td>'
                    f'<td style="background:#E0E7FF; color:#3730A3; font-family:JetBrains Mono,monospace; font-weight:800; font-size:1rem;">TN = {cm.get("tn", 0):,}</td></tr>'
                    f'</tbody></table></div>'
                )
                vta = ev_meta.get("validation_threshold_analysis") or {}
                if vta:
                    t_val = vta.get("tuned_threshold_on_validation")
                    tm_t = vta.get("test_metrics_at_validation_tuned_threshold") or {}
                    st.caption(
                        f"Validation-tuned F1 threshold (selected strictly on 2,500 validation rows, not test): "
                        f"τ = {t_val:.2f} → Test F1 = {float(tm_t.get('f1_score', 0)):.4f}, "
                        f"Test Accuracy = {float(tm_t.get('accuracy', 0)):.4f}."
                    )

            with cal_col:
                st.markdown("#### Probability Calibration Bins (Predicted vs. Empirical Rate)")
                cal_rows_h = []
                for b in tm.get("calibration_bins") or []:
                    if int(b.get("count", 0)) == 0:
                        continue
                    mp = float(b["mean_predicted_prob"])
                    er = float(b["empirical_positive_rate"])
                    gap = float(b["abs_gap"])
                    cal_rows_h.append(
                        f"<tr>"
                        f"<td style='font-family:JetBrains Mono,monospace;'>{_esc(b['bin_label'])}</td>"
                        f"<td style='font-family:JetBrains Mono,monospace;'>{int(b['count']):,}</td>"
                        f"{_prob_cell(mp, '#4F46E5')}"
                        f"{_prob_cell(er, '#0D9488')}"
                        f"<td style='font-family:JetBrains Mono,monospace; font-weight:700;'>{gap:.4f}</td>"
                        f"</tr>"
                    )
                _render_heatbar_table(
                    ["Prob Bin", "Count", "Mean Predicted P(good)", "Empirical Good Rate", "|Gap|"],
                    cal_rows_h,
                )

            # Saved scheduling benchmark summary
            sched_comps = ev_meta.get("scheduling_comparisons") or {}
            if sched_comps:
                st.markdown("#### Saved 3-Mode Timetable Scheduling Benchmarks")
                for sc_key, sc_data in sched_comps.items():
                    st.caption(f"**{sc_data.get('dataset_label', sc_key)}** — {sc_data.get('reference_scoring_note', '')}")
                    s_rows = []
                    for m_key, m_label in (
                        (BBN_MODE_CSP_ONLY, "CSP Only"),
                        (BBN_MODE_HEURISTIC, "CSP + Heuristic BBN"),
                        (BBN_MODE_TRAINED, "CSP + Trained BBN"),
                    ):
                        r = (sc_data.get("modes") or {}).get(m_key) or {}
                        s_rows.append(
                            f"<tr>"
                            f"<td><strong>{m_label}</strong></td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('hard_constraint_violations', '—')}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('scheduled_sessions', 0)}/{r.get('required_sessions', 0)}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('morning_sessions', 0)}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('afternoon_sessions', 0)}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('max_group_daily_periods', 0)} / {r.get('max_faculty_daily_periods', 0)}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:#0F766E;'>{float(r.get('shared_trained_ref_avg_score', 0)):.4f}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{float(r.get('shared_heuristic_ref_avg_score', 0)):.4f}</td>"
                            f"<td style='font-family:JetBrains Mono,monospace;'>{r.get('nodes_explored', 0)} / {r.get('backtracks', 0)}</td>"
                            f"</tr>"
                        )
                    _render_heatbar_table(
                        ["Mode", "Conflicts", "Sessions", "Morning", "Afternoon (P4+)", "Max Daily (Grp/Fac)", "Trained Ref Avg", "Heuristic Ref Avg", "Nodes / BT"],
                        s_rows,
                    )


# ============================================================================
# Page Section Renderers
# ============================================================================

SECTIONS = [
    "Dashboard",
    "Timetable Configuration",
    "Subjects and Faculty",
    "Rooms and Laboratories",
    "Bayesian Network (BBN)",
    "BBN Model Training & Evaluation",
    "Generate Timetable",
    "Results and Downloads",
]

SECTION_LABELS = {
    "Dashboard": "◈  Overview Dashboard",
    "Timetable Configuration": "◫  Slots & Groups",
    "Subjects and Faculty": "▤  Subjects & Faculty",
    "Rooms and Laboratories": "⬡  Rooms & Labs",
    "Bayesian Network (BBN)": "◉  Bayesian Network (BBN)",
    "BBN Model Training & Evaluation": "◎  BBN Training & Evaluation",
    "Generate Timetable": "⚡  Generate Timetable",
    "Results and Downloads": "↓  Results & Exports",
}


def _navigate_to(section_name: str) -> None:
    """Safe `on_click` callback for programmatic sidebar navigation."""
    st.session_state["active_section"] = section_name


def _render_sidebar(manager: TimetableSessionStateManager) -> str:
    with st.sidebar:
        _html(
            '<div class="sb-brand">'
            '<div class="sb-logo">TT</div>'
            '<div><div class="sb-title">Smart Timetable</div>'
            '<div class="sb-sub">CSP Backtracking + BBN</div></div>'
            '</div>'
        )
        _html('<div class="sb-section-label">Workspace</div>')
        if manager.store.get("active_section") not in SECTIONS:
            manager.store["active_section"] = "Dashboard"
        selected = st.radio(
            "Go to section:",
            options=SECTIONS,
            format_func=lambda s: SECTION_LABELS.get(s, s),
            label_visibility="collapsed",
            key="active_section",
        )

        st.markdown("---")
        _html('<div class="sb-section-label">Solver Settings</div>')
        st.checkbox(
            "Enable Forward Checking",
            key="enable_forward_checking",
            help="Prunes conflicting candidates from remaining tasks immediately after each tentative placement.",
        )
        st.checkbox(
            "Use BBN slot ranking",
            key="use_bbn",
            help=(
                "Ranks valid candidate time slots during backtracking using P(SlotQuality=good | evidence) "
                "from the Bayesian Belief Network (`bbn.py`)."
            ),
        )
        if manager.use_bbn:
            st.selectbox(
                "BBN Model Source",
                options=[BBN_MODE_TRAINED, BBN_MODE_HEURISTIC],
                format_func=lambda m: (
                    "Data-Trained BBN (10k rows)" if m == BBN_MODE_TRAINED else "Original Heuristic BBN"
                ),
                key="bbn_source",
                help="Choose between data-trained CPTs loaded from models/trained_bbn.json or original manual heuristic CPTs.",
            )
            if manager.bbn_mode == BBN_MODE_TRAINED:
                ok_tr, _, warn_tr = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
                if not ok_tr:
                    st.warning(f"Trained BBN unavailable: {warn_tr}")

        st.number_input(
            "Max Search Nodes Limit",
            min_value=10,
            max_value=500_000,
            step=1_000,
            key="max_nodes",
            help="Safeguard limit on recursive search nodes explored before stopping.",
        )

        st.markdown("---")
        _html('<div class="sb-section-label">Dataset</div>')
        if st.button("Load Sample Data", **_full_width_kwargs()):
            manager.load_sample_dataset()
            st.success("Reloaded sample dataset.")
            st.rerun()

        if DEFAULT_DEMANDING_DATA_PATH.exists():
            if st.button("Load Extended Benchmark (35s)", **_full_width_kwargs()):
                manager.load_custom_dataset(load_data_from_json(DEFAULT_DEMANDING_DATA_PATH))
                st.success("Loaded 35-session CSE Sem 5 benchmark.")
                st.rerun()

        uploaded_file = st.file_uploader("Upload Custom JSON", type=["json"])
        if uploaded_file is not None:
            try:
                content = json.loads(uploaded_file.getvalue().decode("utf-8"))
                if isinstance(content, dict):
                    file_sig = compute_config_signature(content)
                    if manager.store.get("_last_uploaded_sig") != file_sig:
                        manager.load_custom_dataset(content)
                        manager.store["_last_uploaded_sig"] = file_sig
                        st.success("Custom JSON loaded.")
                else:
                    st.error("Uploaded JSON must be a top-level object.")
            except Exception as exc:
                st.error(f"Could not parse JSON: {exc}")

    return selected


def _render_header(manager: TimetableSessionStateManager) -> None:
    meta = manager.raw_data.get("metadata") or {}
    college = str(meta.get("college") or "Academic Scheduling Studio").strip()
    semester = str(meta.get("semester") or "").strip()
    year = str(meta.get("academic_year") or "").strip()
    eyebrow_parts = [p for p in (college, semester, year) if p]
    eyebrow = " · ".join(eyebrow_parts)

    report = validate_input_data(manager.raw_data)
    valid_pill = (
        '<span class="hero-pill valid-ok">● Inputs Valid</span>'
        if report.is_valid
        else f'<span class="hero-pill valid-err">● {len(report.issues)} Input Issue(s)</span>'
    )
    if manager.bbn_mode == BBN_MODE_TRAINED:
        bbn_pill = '<span class="hero-pill bbn-on">★ BBN: Data-Trained (10k)</span>'
    elif manager.bbn_mode == BBN_MODE_HEURISTIC:
        bbn_pill = '<span class="hero-pill bbn-on">★ BBN: Heuristic Baseline</span>'
    else:
        bbn_pill = '<span class="hero-pill">○ BBN Ranking: OFF</span>'
    fc_pill = (
        '<span class="hero-pill">⚡ Forward Checking</span>'
        if manager.store.get("enable_forward_checking", True)
        else '<span class="hero-pill">○ Pure Backtracking</span>'
    )

    _html(
        f'<div class="hero-banner">'
        f'<div class="hero-top">'
        f'<div class="hero-eyebrow">{_esc(eyebrow)}</div>'
        f'<div class="hero-pills">{valid_pill}{bbn_pill}{fc_pill}</div>'
        f'</div>'
        f'<h1 class="hero-title">Smart College Timetable Generator</h1>'
        f'<p class="hero-desc">Automated, clash-free academic scheduling combining '
        f'<strong>Constraint Satisfaction with Recursive Backtracking</strong> for hard constraints '
        f'and a <strong>Bayesian Belief Network (BBN)</strong> for soft slot-quality ranking.</p>'
        f'</div>'
    )

    if manager.is_result_outdated():
        outdated_reason = manager.store.get("outdated_reason")
        if outdated_reason:
            st.warning(str(outdated_reason))
        else:
            st.warning(
                "Configuration inputs or the **Use BBN slot ranking** setting have been modified since the last timetable was generated. "
                "Go to **Generate Timetable** and click **Regenerate Timetable** to compute an updated schedule."
            )


def _render_dashboard(manager: TimetableSessionStateManager) -> None:
    metrics = compute_dashboard_metrics(manager.raw_data)
    report = validate_input_data(manager.raw_data)

    _html(
        '<div class="section-heading">'
        '<h2>Configuration Overview</h2>'
        '<span>Live metrics derived directly from active dataset</span>'
        '</div>'
    )

    _html(
        f'<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Subjects</span>'
        f'<span class="kpi-icon" style="background:#EEF2FF; color:#4F46E5;">BK</span></div>'
        f'<div class="kpi-value">{metrics["total_subjects"]}</div>'
        f'<div class="kpi-sub">{metrics["total_groups"]} active student group(s)</div></div>'

        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Faculty Members</span>'
        f'<span class="kpi-icon" style="background:#F0FDFA; color:#0D9488;">FC</span></div>'
        f'<div class="kpi-value">{metrics["total_faculty"]}</div>'
        f'<div class="kpi-sub">Instructors with custom availability</div></div>'

        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Total Rooms</span>'
        f'<span class="kpi-icon" style="background:#F0F9FF; color:#0284C7;">RM</span></div>'
        f'<div class="kpi-value">{metrics["total_rooms"]}</div>'
        f'<div class="kpi-sub">{metrics["classrooms_count"]} Classrooms · {metrics["labs_count"]} Labs</div></div>'

        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Weekly Sessions</span>'
        f'<span class="kpi-icon" style="background:#FFFBEB; color:#D97706;">WS</span></div>'
        f'<div class="kpi-value">{metrics["total_weekly_sessions"]}</div>'
        f'<div class="kpi-sub">{metrics["total_required_periods"]} total period-hours required</div></div>'

        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Laboratory Courses</span>'
        f'<span class="kpi-icon" style="background:#F5F3FF; color:#7C3AED;">LB</span></div>'
        f'<div class="kpi-value">{metrics["lab_courses_count"]}</div>'
        f'<div class="kpi-sub">{metrics["lab_sessions_count"]} weekly lab session(s)</div></div>'

        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">Available Time Slots</span>'
        f'<span class="kpi-icon" style="background:#ECFDF5; color:#059669;">TS</span></div>'
        f'<div class="kpi-value">{metrics["total_slots"]}</div>'
        f'<div class="kpi-sub">Across {metrics["working_days_count"]} working day(s)</div></div>'
        f'</div>'
    )

    if report.is_valid:
        _html(
            f'<div class="health-banner ok">'
            f'<div class="health-dot">✓</div>'
            f'<div><div style="font-weight:700; font-size:0.93rem;">Live Input Validation Passed</div>'
            f'<div style="font-size:0.82rem; opacity:0.9;">All {metrics["total_weekly_sessions"]} weekly sessions '
            f'({metrics["total_required_periods"]} total periods) across {metrics["total_groups"]} student group(s) '
            f'are ready for scheduling.</div></div></div>'
        )
    else:
        _html(
            f'<div class="health-banner err">'
            f'<div class="health-dot">!</div>'
            f'<div><div style="font-weight:700; font-size:0.93rem;">{len(report.issues)} Configuration Issue(s) Detected</div>'
            f'<div style="font-size:0.82rem; opacity:0.9;">Fix the highlighted issues before running the backtracking solver.</div></div></div>'
        )
        for issue in report.issues:
            st.warning(f"**[{issue.code}]** ({issue.category}): {issue.message}")

    qa1, qa2, qa3 = st.columns([1.15, 1.35, 1.25])
    with qa1:
        st.button(
            "Open Generate Timetable →",
            type="primary",
            on_click=_navigate_to,
            args=("Generate Timetable",),
            **_full_width_kwargs(),
        )
    with qa2:
        st.button(
            "BBN Training & Evaluation →",
            on_click=_navigate_to,
            args=("BBN Model Training & Evaluation",),
            **_full_width_kwargs(),
        )
    with qa3:
        st.button(
            "Explore BBN & Calculator →",
            on_click=_navigate_to,
            args=("Bayesian Network (BBN)",),
            **_full_width_kwargs(),
        )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Visual workload breakdown cards
    subjects = manager.raw_data.get("subjects") or []
    faculty = manager.raw_data.get("faculty") or []
    total_slots = max(1, metrics["total_slots"])

    col_left, col_right = st.columns(2)
    with col_left:
        sub_bars: List[str] = []
        max_p = max(
            [int(s.get("weekly_sessions", 1)) * int(s.get("duration", 1)) for s in subjects] or [1]
        )
        for s in subjects:
            sid = str(s.get("id") or s.get("subject_id") or "")
            sname = str(s.get("name") or sid)
            grp = str(s.get("group_id") or s.get("student_group") or "")
            sess = int(s.get("weekly_sessions", s.get("required_sessions", 1)))
            dur = int(s.get("duration", 1))
            tot_p = sess * dur
            rtype = str(s.get("room_type") or s.get("required_room_type") or "classroom").lower()
            is_lab = rtype in ("lab", "laboratory") or dur > 1
            _, accent, _, _, _ = _subject_colors(sid)
            pct = (tot_p / max_p) * 100.0
            tag = '<span class="chip lab">LAB</span>' if is_lab else '<span class="chip lec">LEC</span>'
            sub_bars.append(
                f'<div class="bar-row">'
                f'<div class="bar-meta"><span class="bar-name">{tag}{_esc(sname)} '
                f'<span style="color:#64748B; font-weight:500;">({_esc(grp)})</span></span>'
                f'<span class="bar-val">{sess}×{dur}h = {tot_p}p</span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%; background:{accent};"></div></div>'
                f'</div>'
            )
        inner = "".join(sub_bars) if sub_bars else '<div style="color:#94A3B8; font-size:0.84rem;">No subjects configured.</div>'
        _html(
            '<div class="ui-card">'
            '<div class="ui-card-title">Weekly Period Allocation by Subject</div>'
            '<div class="ui-card-sub">Required lecture & consecutive lab hours per week</div>'
            f'{inner}</div>'
        )

    with col_right:
        assigned_by_fac: Dict[str, int] = {}
        for s in subjects:
            fid = str(s.get("faculty_id") or s.get("faculty") or "").strip()
            sess = int(s.get("weekly_sessions", s.get("required_sessions", 1)))
            dur = int(s.get("duration", 1))
            assigned_by_fac[fid] = assigned_by_fac.get(fid, 0) + sess * dur

        fac_bars: List[str] = []
        for f in faculty:
            fid = str(f.get("id") or f.get("faculty_id") or "").strip()
            fname = str(f.get("name") or fid).strip()
            avail_cnt = len(f.get("available_slots") or []) or total_slots
            req_cnt = assigned_by_fac.get(fid, 0)
            pct = min(100.0, (req_cnt / max(1, avail_cnt)) * 100.0)
            color = "#E11D48" if req_cnt > avail_cnt else ("#D97706" if pct > 75 else "#0D9488")
            fac_bars.append(
                f'<div class="bar-row">'
                f'<div class="bar-meta"><span class="bar-name">{_esc(fname)} '
                f'<span style="color:#64748B; font-weight:500;">({_esc(fid)})</span></span>'
                f'<span class="bar-val">{req_cnt} / {avail_cnt} avail ({pct:.0f}%)</span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%; background:{color};"></div></div>'
                f'</div>'
            )
        inner_f = "".join(fac_bars) if fac_bars else '<div style="color:#94A3B8; font-size:0.84rem;">No faculty configured.</div>'
        _html(
            '<div class="ui-card">'
            '<div class="ui-card-title">Faculty Teaching Load vs. Availability</div>'
            '<div class="ui-card-sub">Assigned weekly periods out of each instructor\'s open slots</div>'
            f'{inner_f}</div>'
        )

    # Student Group Weekly Workload Breakdown (updates live when subjects are added/deleted)
    workloads = compute_workload_breakdowns(manager.raw_data)
    group_list = manager.raw_data.get("groups") or []
    grp_bars: List[str] = []
    for g in group_list:
        gid = str(g.get("id") or g.get("group_id") or "").strip()
        gname = str(g.get("name") or gid).strip()
        g_stats = workloads["groups"].get(gid, {"subjects": 0, "sessions": 0, "periods": 0})
        pct_g = min(100.0, (g_stats["periods"] / max(1, total_slots)) * 100.0)
        g_color = "#E11D48" if g_stats["periods"] > total_slots else ("#D97706" if pct_g > 75 else "#4F46E5")
        grp_bars.append(
            f'<div class="bar-row">'
            f'<div class="bar-meta"><span class="bar-name">{_esc(gname)} '
            f'<span style="color:#64748B; font-weight:500;">({_esc(gid)})</span></span>'
            f'<span class="bar-val">{g_stats["subjects"]} subj · {g_stats["sessions"]} sess · {g_stats["periods"]} / {total_slots}p ({pct_g:.0f}%)</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct_g:.1f}%; background:{g_color};"></div></div>'
            f'</div>'
        )
    inner_g = "".join(grp_bars) if grp_bars else '<div style="color:#94A3B8; font-size:0.84rem;">No student groups configured.</div>'
    _html(
        '<div class="ui-card">'
        '<div class="ui-card-title">Student Group Weekly Workload</div>'
        '<div class="ui-card-sub">Active subjects, weekly sessions, and required periods per section</div>'
        f'{inner_g}</div>'
    )

    _html(
        '<div class="algo-grid">'
        '<div class="algo-card">'
        '<div style="font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:#4F46E5; margin-bottom:0.2rem;">Algorithm 1 · Hard Constraints</div>'
        '<div style="font-size:0.98rem; font-weight:800; color:#0F172A; margin-bottom:0.3rem;">CSP with Recursive Backtracking</div>'
        '<div style="font-size:0.82rem; color:#475569; line-height:1.5;">Uses Most Constrained Variable (MCV) task selection, '
        'LCV tie-breaking, and Forward Checking to guarantee zero clashes, room compatibility, capacity bounds, '
        'and consecutive laboratory blocks.</div></div>'
        '<div class="algo-card teal">'
        '<div style="font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:0.07em; color:#0D9488; margin-bottom:0.2rem;">Algorithm 2 · Soft Preferences</div>'
        '<div style="font-size:0.98rem; font-weight:800; color:#0F172A; margin-bottom:0.3rem;">Bayesian Belief Network (BBN)</div>'
        '<div style="font-size:0.82rem; color:#475569; line-height:1.5;">Ranks valid candidate slots highest-first using '
        'exact inference <code>P(SlotQuality=good | evidence)</code> over TimeOfDay, SessionType, GroupLoad, '
        'and FacultyLoad by marginalizing hidden comfort nodes.</div></div>'
        '</div>'
    )


def _render_timetable_configuration(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Time Slots & Student Groups</h2>'
        '<span>Define working days, daily period blocks, and academic sections</span>'
        '</div>'
    )

    tab_slots, tab_groups = st.tabs(["Available Time Slots", "Student Groups / Sections"])

    with tab_slots:
        slots = manager.raw_data.get("slots") or []
        if slots:
            days = _sort_days([str(s.get("day") or "").strip() for s in slots if s.get("day")])
            periods = sorted({int(s.get("period", 1)) for s in slots})
            lookup = {
                (str(s.get("day") or "").strip(), int(s.get("period", 1))): s
                for s in slots
            }
            th = '<th class="left">Period</th>' + "".join(f"<th>{_esc(d)}</th>" for d in days)
            rows_h: List[str] = []
            for p in periods:
                tod = "morning" if p <= 2 else ("midday" if p == 3 else "afternoon")
                tds = [f'<td class="left">Period {p} <span class="tt-tod-tag {tod}">{tod}</span></td>']
                for d in days:
                    item = lookup.get((d, p))
                    if item:
                        sid = str(item.get("id") or item.get("slot_id") or "")
                        tr = f"{item.get('start', '')}–{item.get('end', '')}"
                        tds.append(
                            f'<td><div style="background:#EEF2FF; border:1px solid #C7D2FE; border-radius:8px; padding:0.3rem 0.45rem;">'
                            f'<div style="font-family:JetBrains Mono,monospace; font-size:0.73rem; font-weight:700; color:#3730A3;">{_esc(sid)}</div>'
                            f'<div style="font-size:0.69rem; color:#4338CA;">{_esc(tr)}</div></div></td>'
                        )
                    else:
                        tds.append('<td><span style="color:#CBD5E1;">—</span></td>')
                rows_h.append(f"<tr>{''.join(tds)}</tr>")
            _html(f'<div class="matrix-wrap"><table class="matrix-tbl"><thead><tr>{th}</tr></thead><tbody>{"".join(rows_h)}</tbody></table></div>')

            with st.expander("View Raw Time Slots Table", expanded=False):
                st.dataframe(pd.DataFrame(slots), hide_index=True, **_full_width_kwargs())
        else:
            st.info("No time slots configured. Add slots below or click 'Load Sample Data'.")

        c_add, c_del = st.columns([2.2, 1])
        with c_add:
            with st.expander("Add or Update Time Slot", expanded=False):
                with st.form("add_slot_form"):
                    c1, c2, c3 = st.columns(3)
                    slot_id = c1.text_input("Slot ID (e.g., THU_1)", value="THU_1")
                    day = c2.selectbox("Working Day", options=CANONICAL_DAY_ORDER[:6], index=3)
                    period = c3.number_input("Period Number", min_value=1, max_value=12, value=1, step=1)
                    c4, c5 = st.columns(2)
                    start_time = c4.text_input("Start Time (HH:MM)", value="09:00")
                    end_time = c5.text_input("End Time (HH:MM)", value="10:00")
                    if st.form_submit_button("Save Time Slot", type="primary"):
                        if not slot_id.strip():
                            st.error("Slot ID cannot be empty.")
                        else:
                            manager.add_or_update_slot(slot_id, day, int(period), start_time, end_time)
                            st.success(f"Saved time slot '{slot_id.strip()}'.")
                            st.rerun()
        with c_del:
            if slots:
                with st.expander("Remove Time Slot", expanded=False):
                    slot_ids = [str(s.get("id") or s.get("slot_id") or "") for s in slots]
                    del_id = st.selectbox("Select Slot ID", options=slot_ids)
                    if st.button("Remove Selected Slot", **_full_width_kwargs()):
                        manager.remove_slot(del_id)
                        st.success(f"Removed '{del_id}'.")
                        st.rerun()

    with tab_groups:
        groups = manager.raw_data.get("groups") or []
        if groups:
            max_sz = max([int(g.get("size", 1)) for g in groups] or [1])
            cards: List[str] = []
            for g in groups:
                gid = str(g.get("id") or g.get("group_id") or "")
                gname = str(g.get("name") or gid)
                gsize = int(g.get("size", 0))
                pct = (gsize / max(1, max_sz)) * 100.0
                cards.append(
                    f'<div class="entity-card">'
                    f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">'
                    f'<span class="chip mono lec">{_esc(gid)}</span>'
                    f'<span style="font-family:JetBrains Mono,monospace; font-weight:700; font-size:0.88rem; color:#0F172A;">{gsize} students</span>'
                    f'</div>'
                    f'<div style="font-weight:700; font-size:0.95rem; color:#0F172A; margin-bottom:0.55rem;">{_esc(gname)}</div>'
                    f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%; background:#4F46E5;"></div></div>'
                    f'</div>'
                )
            _html(f'<div class="entity-grid">{"".join(cards)}</div>')
            with st.expander("View Raw Student Groups Table", expanded=False):
                st.dataframe(pd.DataFrame(groups), hide_index=True, **_full_width_kwargs())
        else:
            st.info("No student groups configured.")

        with st.expander("Add or Update Student Group", expanded=False):
            with st.form("add_group_form"):
                g1, g2, g3 = st.columns(3)
                group_id = g1.text_input("Group ID (e.g., CSE_3A)", value="CSE_3A")
                group_name = g2.text_input("Group Name", value="CSE Semester 3 - Section A")
                group_size = g3.number_input("Student Count / Size", min_value=1, max_value=500, value=55, step=1)
                if st.form_submit_button("Save Student Group", type="primary"):
                    if not group_id.strip():
                        st.error("Group ID cannot be empty.")
                    else:
                        manager.add_or_update_group(group_id, group_name, int(group_size))
                        st.success(f"Saved student group '{group_id.strip()}'.")
                        st.rerun()


def _render_delete_confirmation_body(
    manager: TimetableSessionStateManager,
    target: Dict[str, Any],
) -> None:
    """Shared confirmation body used by `@st.dialog('Delete Subject?')` and inline fallback."""
    sid = str(target.get("id") or "").strip()
    sname = str(target.get("name") or sid).strip()
    fid = str(target.get("faculty_id") or "").strip()
    fname = str(target.get("faculty_name") or fid).strip()
    gid = str(target.get("group_id") or "").strip()
    sess = int(target.get("weekly_sessions", 1))
    dur = int(target.get("duration", 1))
    tot_p = sess * dur
    fac_display = f"{fname} ({fid})" if fname and fname != fid else fid
    sess_display = (
        f"{sess} ({dur} consecutive periods each = {tot_p} periods/week)"
        if dur > 1
        else f"{sess}"
    )

    st.markdown(f"Are you sure you want to delete **{sname} ({sid})**?")
    _html(
        f'<div class="delete-confirm-box">'
        f'<strong>Faculty:</strong> {_esc(fac_display)}<br/>'
        f'<strong>Student Group:</strong> {_esc(gid)}<br/>'
        f'<strong>Weekly Sessions:</strong> {_esc(sess_display)}'
        f'</div>'
    )
    st.caption(
        "Deleting this subject will remove its scheduling requirements from the active dataset. "
        "Any previously generated timetable will need to be regenerated."
    )

    c_cancel, c_confirm = st.columns(2)
    with c_cancel:
        if st.button("Cancel", key="cancel_delete_subject_btn", **_full_width_kwargs()):
            manager.store["pending_delete_subject"] = None
            st.rerun()
    with c_confirm:
        if st.button(
            "Confirm Delete",
            icon=":material/delete:",
            key="confirm_delete_subject_btn",
            **_full_width_kwargs(),
        ):
            res = manager.delete_subject(subject_id=sid, group_id=gid)
            if res.get("deleted"):
                manager.store["subject_action_feedback"] = {
                    "level": "success",
                    "message": res["message"],
                    "outdated_notice": res.get("outdated_message"),
                }
            else:
                manager.store["subject_action_feedback"] = {
                    "level": "warning",
                    "message": res["message"],
                    "outdated_notice": None,
                }
            st.rerun()


if st is not None and hasattr(st, "dialog"):
    @st.dialog("Delete Subject?")
    def _open_delete_subject_dialog(
        manager: TimetableSessionStateManager,
        target: Dict[str, Any],
    ) -> None:
        _render_delete_confirmation_body(manager, target)
else:
    def _open_delete_subject_dialog(
        manager: TimetableSessionStateManager,
        target: Dict[str, Any],
    ) -> None:
        manager.store["pending_delete_subject"] = copy.deepcopy(target)


def _render_subjects_and_faculty(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Subjects & Faculty Management</h2>'
        '<span>Manage course requirements, laboratory durations, and instructor availability</span>'
        '</div>'
    )

    all_slot_ids = [
        str(s.get("id") or s.get("slot_id") or "").strip()
        for s in (manager.raw_data.get("slots") or [])
        if s.get("id") or s.get("slot_id")
    ]
    all_faculty_ids = [
        str(f.get("id") or f.get("faculty_id") or "").strip()
        for f in (manager.raw_data.get("faculty") or [])
        if f.get("id") or f.get("faculty_id")
    ]
    all_group_ids = [
        str(g.get("id") or g.get("group_id") or "").strip()
        for g in (manager.raw_data.get("groups") or [])
        if g.get("id") or g.get("group_id")
    ]
    fac_name_map = {
        str(f.get("id") or f.get("faculty_id") or "").strip(): str(f.get("name") or f.get("id") or "").strip()
        for f in (manager.raw_data.get("faculty") or [])
    }

    tab_subjects, tab_faculty = st.tabs(["Subjects & Lab Requirements", "Faculty Availability Matrix"])

    with tab_subjects:
        # Consume and render any post-action notification cleanly after rerun
        feedback = manager.store.get("subject_action_feedback")
        if isinstance(feedback, dict):
            manager.store["subject_action_feedback"] = None
            lvl = feedback.get("level", "info")
            msg = str(feedback.get("message") or "")
            if msg:
                if lvl == "success":
                    st.success(msg)
                elif lvl == "warning":
                    st.warning(msg)
                elif lvl == "error":
                    st.error(msg)
                else:
                    st.info(msg)
            outdated_note = feedback.get("outdated_notice")
            if outdated_note:
                st.warning(str(outdated_note))

        # Optional safety enhancement: Undo Last Deletion bar
        undo_entry = manager.store.get("last_deleted_subject")
        if isinstance(undo_entry, dict) and isinstance(undo_entry.get("subject"), dict):
            u_sub = undo_entry["subject"]
            u_id = str(u_sub.get("id") or u_sub.get("subject_id") or "").strip()
            u_name = str(u_sub.get("name") or u_id).strip()
            u_grp = str(u_sub.get("group_id") or u_sub.get("student_group") or "").strip()
            u_col1, u_col2 = st.columns([3.2, 1.15])
            with u_col1:
                _html(
                    f'<div class="undo-banner">'
                    f'<strong>Recently deleted:</strong> {_esc(u_name)} '
                    f'(<span style="font-family:JetBrains Mono,monospace;">{_esc(u_id)}</span>'
                    f'{(" · " + _esc(u_grp)) if u_grp else ""}) — restore it with one click if removed by mistake.'
                    f'</div>'
                )
            with u_col2:
                if st.button(
                    "Undo Last Deletion",
                    icon=":material/undo:",
                    key="undo_last_subject_delete_btn",
                    **_full_width_kwargs(),
                ):
                    u_res = manager.undo_last_subject_deletion()
                    manager.store["subject_action_feedback"] = {
                        "level": "success" if u_res.get("restored") else "warning",
                        "message": u_res.get("message", ""),
                        "outdated_notice": (
                            manager.store.get("outdated_reason")
                            if u_res.get("restored") and u_res.get("timetable_outdated")
                            else None
                        ),
                    }
                    st.rerun()
            st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

        # Inline confirmation fallback only when `st.dialog` is unavailable
        if (st is None or not hasattr(st, "dialog")) and isinstance(manager.store.get("pending_delete_subject"), dict):
            with st.container(border=True):
                st.markdown("#### Delete Subject?")
                _render_delete_confirmation_body(manager, manager.store["pending_delete_subject"])

        subjects = manager.raw_data.get("subjects") or []
        if subjects:
            seen_key_counts: Dict[str, int] = {}
            for row_start in range(0, len(subjects), 3):
                row_items = subjects[row_start : row_start + 3]
                cols = st.columns(3, gap="medium")
                for col, sub in zip(cols, row_items):
                    sid = str(sub.get("id") or sub.get("subject_id") or "").strip()
                    sname = str(sub.get("name") or sid).strip()
                    fid = str(sub.get("faculty_id") or sub.get("faculty") or "").strip()
                    fname = fac_name_map.get(fid, fid)
                    gid = str(sub.get("group_id") or sub.get("student_group") or "").strip()
                    sess = int(sub.get("weekly_sessions", sub.get("required_sessions", 1)))
                    dur = int(sub.get("duration", 1))
                    rtype = str(sub.get("room_type") or sub.get("required_room_type") or "classroom").lower()
                    cap = int(sub.get("required_capacity", 0))
                    res_list = sub.get("required_resources") or []
                    is_lab = rtype in ("lab", "laboratory") or dur > 1
                    _, accent, _, _, pill_bg = _subject_colors(sid)
                    type_chip = '<span class="chip lab">LAB</span>' if is_lab else '<span class="chip lec">LECTURE</span>'
                    res_chips = "".join(f'<span class="chip">{_esc(r)}</span>' for r in res_list) or '<span class="chip">standard</span>'

                    base_token = f"{_safe_widget_key_token(sid)}__{_safe_widget_key_token(gid)}"
                    occ = seen_key_counts.get(base_token, 0)
                    seen_key_counts[base_token] = occ + 1
                    unique_key = f"del_sub_{base_token}" if occ == 0 else f"del_sub_{base_token}_{occ}"

                    with col:
                        with st.container(border=True):
                            _html(
                                f'<div class="sub-card-accent" style="background:{accent};"></div>'
                                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.35rem;">'
                                f'<span class="chip mono" style="background:{pill_bg}; color:{accent}; border-color:transparent;">{_esc(sid)}</span>'
                                f'{type_chip}</div>'
                                f'<div style="font-weight:700; font-size:0.95rem; color:#0F172A; margin-bottom:0.38rem;">{_esc(sname)}</div>'
                                f'<div style="font-size:0.8rem; color:#475569; line-height:1.55; margin-bottom:0.45rem;">'
                                f'<strong>Faculty:</strong> {_esc(fname)} ({_esc(fid)})<br/>'
                                f'<strong>Group:</strong> {_esc(gid)} · <strong>Seats:</strong> {cap}<br/>'
                                f'<strong>Load:</strong> {sess} session(s)/wk × {dur} period(s)</div>'
                                f'<div>{res_chips}</div>'
                                f'<div class="sub-card-divider"></div>'
                            )
                            foot_l, foot_r = st.columns([1.25, 1.05])
                            with foot_l:
                                _html(f'<div class="sub-card-foot-meta">{sess * dur} period(s)/wk</div>')
                            with foot_r:
                                if st.button(
                                    "Delete",
                                    icon=":material/delete:",
                                    key=unique_key,
                                    help=f"Delete {sname} ({sid}) for {gid}",
                                    **_full_width_kwargs(),
                                ):
                                    target_payload = {
                                        "id": sid,
                                        "name": sname,
                                        "faculty_id": fid,
                                        "faculty_name": fname,
                                        "group_id": gid,
                                        "weekly_sessions": sess,
                                        "duration": dur,
                                        "room_type": rtype,
                                    }
                                    manager.store["pending_delete_subject"] = target_payload
                                    _open_delete_subject_dialog(manager, target_payload)

            with st.expander("View Raw Subjects Table", expanded=False):
                st.dataframe(pd.DataFrame(subjects), hide_index=True, **_full_width_kwargs())
        else:
            _html(
                '<div class="empty-state-card">'
                '<div style="font-size:1.05rem; font-weight:800; color:#0F172A; margin-bottom:0.35rem;">'
                'No Subjects or Laboratory Courses Configured</div>'
                '<div style="font-size:0.86rem; color:#475569; max-width:560px; margin:0 auto;">'
                'No subjects or laboratory courses are currently available. Add a subject using the form below or load a sample dataset.'
                '</div></div>'
            )
            ec1, ec2, _ = st.columns([1.15, 1.4, 1.45])
            with ec1:
                if st.button("Load Sample Data", key="empty_restore_sample_btn", type="primary", **_full_width_kwargs()):
                    manager.load_sample_dataset()
                    st.rerun()
            with ec2:
                if DEFAULT_DEMANDING_DATA_PATH.exists():
                    if st.button("Load Extended Benchmark (35s)", key="empty_restore_bench_btn", **_full_width_kwargs()):
                        manager.load_custom_dataset(load_data_from_json(DEFAULT_DEMANDING_DATA_PATH))
                        st.rerun()

        with st.expander("Add or Update Subject / Laboratory Course", expanded=not bool(subjects)):
            with st.form("subject_form"):
                c1, c2 = st.columns(2)
                sub_id = c1.text_input("Subject ID (e.g., DSA, DSA_LAB)", value="CN")
                sub_name = c2.text_input("Subject Name", value="Computer Networks")

                c3, c4, c5 = st.columns(3)
                fac_id = c3.selectbox("Assigned Faculty ID", options=all_faculty_ids or ["FAC_01"])
                grp_id = c4.selectbox("Student Group", options=all_group_ids or ["CSE_3A"])
                room_type = c5.selectbox("Required Room Type", options=["classroom", "lab"])

                c6, c7, c8 = st.columns(3)
                weekly_sessions = c6.number_input("Weekly Sessions", min_value=1, max_value=15, value=3, step=1)
                duration = c7.number_input("Session Duration (Consecutive Periods)", min_value=1, max_value=4, value=1, step=1)
                req_cap = c8.number_input("Required Seating Capacity", min_value=1, max_value=300, value=50, step=5)

                req_res_str = st.text_input(
                    "Required Equipment / Resources (comma-separated, e.g., projector, computers)",
                    value="projector",
                )
                if st.form_submit_button("Save Subject", type="primary"):
                    if not sub_id.strip():
                        st.error("Subject ID cannot be empty.")
                    else:
                        res_list = [r.strip() for r in req_res_str.split(",") if r.strip()]
                        manager.add_or_update_subject(
                            subject_id=sub_id,
                            name=sub_name or sub_id,
                            faculty_id=fac_id,
                            group_id=grp_id,
                            weekly_sessions=int(weekly_sessions),
                            duration=int(duration),
                            room_type=room_type,
                            required_capacity=int(req_cap),
                            required_resources=res_list,
                        )
                        manager.store["subject_action_feedback"] = {
                            "level": "success",
                            "message": f"Saved subject '{(sub_name or sub_id).strip()} ({sub_id.strip()})'.",
                            "outdated_notice": None,
                        }
                        st.rerun()

    with tab_faculty:
        faculty_list = manager.raw_data.get("faculty") or []
        if faculty_list and all_slot_ids:
            th = '<th class="left">Instructor</th>' + "".join(
                f"<th>{_esc(sid)}</th>" for sid in all_slot_ids
            ) + "<th>Open</th>"
            rows_h: List[str] = []
            for f in faculty_list:
                fid = str(f.get("id") or f.get("faculty_id") or "").strip()
                fname = str(f.get("name") or fid).strip()
                dept = str(f.get("department") or "").strip()
                avail_set = set(f.get("available_slots") or all_slot_ids)
                tds = [
                    f'<td class="left">{_esc(fname)}<br/>'
                    f'<span style="font-size:0.71rem; color:#64748B; font-family:JetBrains Mono,monospace;">{_esc(fid)}'
                    f'{(" · " + _esc(dept)) if dept else ""}</span></td>'
                ]
                open_cnt = 0
                for sid in all_slot_ids:
                    if sid in avail_set:
                        open_cnt += 1
                        tds.append('<td><span class="avail-yes">✓</span></td>')
                    else:
                        tds.append('<td><span class="avail-no">–</span></td>')
                tds.append(f'<td style="font-family:JetBrains Mono,monospace; font-weight:700; color:#0F766E;">{open_cnt}/{len(all_slot_ids)}</td>')
                rows_h.append(f"<tr>{''.join(tds)}</tr>")
            _html(f'<div class="matrix-wrap"><table class="matrix-tbl"><thead><tr>{th}</tr></thead><tbody>{"".join(rows_h)}</tbody></table></div>')
            with st.expander("View Raw Faculty Table", expanded=False):
                st.dataframe(pd.DataFrame(faculty_list), hide_index=True, **_full_width_kwargs())
        elif faculty_list:
            st.dataframe(pd.DataFrame(faculty_list), hide_index=True, **_full_width_kwargs())
        else:
            st.info("No faculty members configured.")

        with st.expander("Add or Update Faculty Availability", expanded=False):
            with st.form("faculty_form"):
                f1, f2, f3 = st.columns(3)
                fid = f1.text_input("Faculty ID", value="FAC_01")
                fname = f2.text_input("Faculty Name", value="Dr. Ananya Rao")
                fdept = f3.text_input("Department", value="CSE")
                avail_slots = st.multiselect("Available Time Slots", options=all_slot_ids, default=all_slot_ids)
                if st.form_submit_button("Save Faculty Member", type="primary"):
                    manager.add_or_update_faculty(fid, fname, avail_slots, fdept)
                    st.success(f"Updated availability for faculty '{fid.strip()}'.")
                    st.rerun()


def _render_rooms_and_laboratories(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Classrooms & Laboratories</h2>'
        '<span>Seating capacities, room types, equipment tags, and open slot coverage</span>'
        '</div>'
    )

    rooms = manager.raw_data.get("rooms") or []
    all_slot_ids = [
        str(s.get("id") or s.get("slot_id") or "").strip()
        for s in (manager.raw_data.get("slots") or [])
        if s.get("id") or s.get("slot_id")
    ]
    total_slots = max(1, len(all_slot_ids))

    classrooms = [
        r for r in rooms
        if str(r.get("type") or r.get("room_type") or "classroom").strip().lower() == "classroom"
    ]
    labs = [
        r for r in rooms
        if str(r.get("type") or r.get("room_type") or "").strip().lower() in ("lab", "laboratory")
    ]

    def _room_cards_html(room_list: List[Dict[str, Any]], is_lab: bool) -> str:
        if not room_list:
            return '<div class="ui-card" style="color:#94A3B8; font-size:0.85rem;">None configured.</div>'
        accent = "#0D9488" if is_lab else "#4F46E5"
        badge = '<span class="chip lab">LABORATORY</span>' if is_lab else '<span class="chip lec">CLASSROOM</span>'
        cards: List[str] = []
        for r in room_list:
            rid = str(r.get("id") or r.get("room_id") or "")
            rname = str(r.get("name") or rid)
            cap = int(r.get("capacity", 0))
            avail_len = len(r.get("available_slots") or all_slot_ids)
            pct = min(100.0, (avail_len / total_slots) * 100.0)
            res_chips = "".join(f'<span class="chip">{_esc(res)}</span>' for res in (r.get("resources") or []))
            cards.append(
                f'<div class="entity-card" style="border-left:4px solid {accent}; margin-bottom:0.75rem;">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.3rem;">'
                f'<span class="chip mono">{_esc(rid)}</span>{badge}</div>'
                f'<div style="font-weight:700; font-size:0.98rem; color:#0F172A; margin-bottom:0.35rem;">{_esc(rname)}</div>'
                f'<div style="display:flex; justify-content:space-between; font-size:0.8rem; color:#475569; margin-bottom:0.3rem;">'
                f'<span>Capacity: <strong>{cap} seats</strong></span>'
                f'<span style="font-family:JetBrains Mono,monospace;">{avail_len}/{total_slots} slots open</span></div>'
                f'<div class="bar-track" style="margin-bottom:0.55rem;"><div class="bar-fill" style="width:{pct:.1f}%; background:{accent};"></div></div>'
                f'<div>{res_chips}</div></div>'
            )
        return "".join(cards)

    col_c, col_l = st.columns(2)
    with col_c:
        st.markdown(f"#### Standard Classrooms ({len(classrooms)})")
        _html(_room_cards_html(classrooms, is_lab=False))
    with col_l:
        st.markdown(f"#### Laboratories ({len(labs)})")
        _html(_room_cards_html(labs, is_lab=True))

    if rooms:
        with st.expander("View Raw Rooms Table", expanded=False):
            st.dataframe(pd.DataFrame(rooms), hide_index=True, **_full_width_kwargs())

    with st.expander("Add or Update Classroom / Laboratory", expanded=False):
        with st.form("room_form"):
            r1, r2, r3, r4 = st.columns(4)
            room_id = r1.text_input("Room ID", value="ROOM_101")
            room_name = r2.text_input("Room Name", value="Lecture Hall 101")
            room_type = r3.selectbox("Room Type", options=["classroom", "lab"])
            capacity = r4.number_input("Seating Capacity", min_value=1, max_value=500, value=70, step=5)

            res_str = st.text_input(
                "Available Equipment / Resources (comma-separated)",
                value="projector, whiteboard",
            )
            avail_slots = st.multiselect("Available Time Slots", options=all_slot_ids, default=all_slot_ids)
            if st.form_submit_button("Save Room", type="primary"):
                res_list = [r.strip() for r in res_str.split(",") if r.strip()]
                manager.add_or_update_room(
                    room_id=room_id,
                    name=room_name,
                    room_type=room_type,
                    capacity=int(capacity),
                    available_slots=avail_slots,
                    resources=res_list,
                )
                st.success(f"Saved {room_type} '{room_id.strip()}'.")
                st.rerun()


def _render_bbn_page(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Bayesian Belief Network (BBN)</h2>'
        '<span>Probabilistic soft-preference model for candidate slot ranking</span>'
        '</div>'
    )
    status_color = "#0F766E" if manager.use_bbn else "#475569"
    status_bg = "#F0FDFA" if manager.use_bbn else "#F1F5F9"
    status_border = "#99F6E4" if manager.use_bbn else "#CBD5E1"
    if manager.bbn_mode == BBN_MODE_TRAINED:
        status_text = "ENABLED (Data-Trained BBN) — valid slots ranked highest trained P(SlotQuality = good | evidence) first"
    elif manager.bbn_mode == BBN_MODE_HEURISTIC:
        status_text = "ENABLED (Original Heuristic BBN) — valid slots ranked using preserved heuristic CPTs"
    else:
        status_text = "DISABLED (CSP Only) — solver uses standard CSP heuristic ordering"
    _html(
        f'<div style="background:{status_bg}; border:1px solid {status_border}; border-radius:12px; '
        f'padding:0.7rem 1rem; margin-bottom:1rem; font-size:0.84rem; color:{status_color}; font-weight:600;">'
        f'Sidebar setting · Active Mode: {status_text}</div>'
    )
    preferred = BBN_MODE_HEURISTIC if manager.bbn_mode == BBN_MODE_HEURISTIC else BBN_MODE_TRAINED
    _render_bbn_network_and_cpts(show_calculator=True, preferred_model_source=preferred)


def _render_outcome_banners_and_grids(
    manager: TimetableSessionStateManager,
    outcome: PipelineExecutionOutcome,
) -> None:
    """Renders validation status, stats, BBN score cards, color-coded timetable grid, session table, and CSV download."""
    if not outcome.is_valid_and_successful:
        if manager.is_result_outdated():
            st.warning(
                "This error reflects a previous dataset/configuration that has since been modified. "
                "Click **Regenerate Timetable** to re-run validation and scheduling on the updated dataset."
            )
        st.error(f"**[{outcome.status_code}]** {outcome.user_message}")

        if outcome.stage_failed == "INPUT_VALIDATION" and outcome.input_report is not None:
            st.subheader("Input Validation Issues")
            for issue in outcome.input_report.issues:
                st.warning(f"- **[{issue.code}]** ({issue.category}): {issue.message}")
        elif outcome.stage_failed == "POST_VALIDATION" and outcome.timetable_audit_report is not None:
            st.subheader("Post-Scheduling Constraint Violations Detected")
            for issue in outcome.timetable_audit_report.issues:
                st.warning(f"- **[{issue.code}]** ({issue.category}): {issue.message}")

        if outcome.suggestions:
            st.info("**Suggested Actions:**\n" + "\n".join(f"- {s}" for s in outcome.suggestions))

        if outcome.schedule_result is not None:
            stats = outcome.schedule_result.statistics
            _html(
                f'<div class="kpi-grid-4">'
                f'<div class="kpi-card"><div class="kpi-label">Nodes Explored</div><div class="kpi-value mono">{stats.nodes_explored}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Candidates Tested</div><div class="kpi-value mono">{stats.candidates_tested}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Backtracks</div><div class="kpi-value mono">{stats.backtracks}</div></div>'
                f'<div class="kpi-card"><div class="kpi-label">Execution Time</div><div class="kpi-value mono">{stats.execution_time_ms:.2f} ms</div></div>'
                f'</div>'
            )
        return

    res = outcome.schedule_result
    audit = outcome.timetable_audit_report
    prepared = outcome.prepared_data or {}
    slots = prepared.get("slots") or []
    is_outdated = manager.is_result_outdated()

    if is_outdated:
        reason = manager.store.get("outdated_reason") or (
            "The active dataset or solver configuration changed since this timetable was generated. "
            "Please regenerate the timetable before using or exporting it."
        )
        _html(
            f'<div class="outdated-banner">'
            f'<div style="font-weight:800; font-size:0.95rem; margin-bottom:0.2rem;">Outdated Timetable Result — Regeneration Required</div>'
            f'<div style="font-size:0.83rem;">{_esc(reason)}</div>'
            f'<div style="font-size:0.78rem; margin-top:0.35rem; opacity:0.88;">'
            f'CSV export is disabled until a fresh conflict-free schedule is generated on the current dataset.'
            f'</div></div>'
        )
        dl_col, _ = st.columns([1.6, 2.4])
        with dl_col:
            st.download_button(
                label="Download Timetable CSV (Disabled — Outdated)",
                data=b"",
                file_name="generated_timetable.csv",
                mime="text/csv",
                disabled=True,
                key="disabled_outdated_csv_btn",
                **_full_width_kwargs(),
            )
        with st.expander("View Previous (Outdated) Timetable Snapshot — Read-Only", expanded=False):
            if res is not None:
                stale_df = build_master_schedule_dataframe(res.timetable, slots, include_bbn_scores=False)
                st.dataframe(stale_df, hide_index=True, **_full_width_kwargs())
        return

    audit_summary = audit.summary if audit is not None else "Independent constraint audit passed with 0 conflicts."
    _html(
        f'<div class="health-banner ok">'
        f'<div class="health-dot">✓</div>'
        f'<div><div style="font-weight:800; font-size:0.96rem;">Validated Conflict-Free Timetable · {_esc(outcome.user_message)}</div>'
        f'<div style="font-size:0.81rem; opacity:0.9;">{_esc(audit_summary)}</div></div></div>'
    )

    if outcome.bbn_warning:
        st.warning(outcome.bbn_warning)

    bbn_details: Dict[str, Dict[str, Any]] = {}
    avg_bbn_score = 0.0
    if res is not None:
        stats = res.statistics
        eval_model: Optional[BBNModel] = None
        if outcome.bbn_model_source == BBN_MODE_HEURISTIC:
            eval_model = get_heuristic_bbn()
        else:
            ok_tr, tr_m, _ = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
            eval_model = tr_m if (ok_tr and tr_m is not None) else get_heuristic_bbn()

        bbn_details, avg_bbn_score = evaluate_timetable_sessions(res.timetable, slots, model=eval_model)
        session_scores = [d["bbn_score"] for d in bbn_details.values()] if bbn_details else [0.0]

        if outcome.bbn_model_source == BBN_MODE_TRAINED:
            mode_label = "Trained BBN"
            mode_sub = "Data-trained CPTs active (10k rows)"
        elif outcome.bbn_model_source == BBN_MODE_HEURISTIC:
            mode_label = "Heuristic BBN"
            mode_sub = "Original manual CPTs active"
        else:
            mode_label = "CSP Only"
            mode_sub = f"BBN off · scored via {'Trained' if (eval_model and eval_model.is_trained) else 'Heuristic'} ref"
        conflicts = len(audit.issues) if audit else 0

        _html(
            '<div class="section-heading" style="margin-top:0.2rem;">'
            '<h2>BBN Slot Quality & Solver Summary</h2>'
            '<span>Hard-constraint audit + soft-preference probability scores</span>'
            '</div>'
        )
        _html(
            f'<div class="kpi-grid-4">'
            f'<div class="kpi-card highlight-indigo"><div class="kpi-label">Ranking Mode</div>'
            f'<div class="kpi-value" style="font-size:1.38rem; color:#3730A3;">{mode_label}</div>'
            f'<div class="kpi-sub">{mode_sub}</div></div>'

            f'<div class="kpi-card highlight-teal"><div class="kpi-label">Average BBN Score</div>'
            f'<div class="kpi-value mono" style="color:#0F766E;">{avg_bbn_score:.4f}</div>'
            f'<div class="kpi-sub">{avg_bbn_score * 100:.1f}% mean P(good | evidence)</div></div>'

            f'<div class="kpi-card"><div class="kpi-label">Highest Session Score</div>'
            f'<div class="kpi-value mono">{max(session_scores):.4f}</div>'
            f'<div class="kpi-sub">Best single session placement</div></div>'

            f'<div class="kpi-card"><div class="kpi-label">Lowest Session Score</div>'
            f'<div class="kpi-value mono">{min(session_scores):.4f}</div>'
            f'<div class="kpi-sub">Most constrained placement</div></div>'
            f'</div>'
        )

        _html(
            f'<div class="kpi-grid-4">'
            f'<div class="kpi-card"><div class="kpi-label">Scheduled Sessions</div>'
            f'<div class="kpi-value mono">{len(res.timetable)} / {stats.tasks_count}</div>'
            f'<div class="kpi-sub">{conflicts} hard-constraint conflicts</div></div>'

            f'<div class="kpi-card"><div class="kpi-label">Search Nodes</div>'
            f'<div class="kpi-value mono">{stats.nodes_explored}</div>'
            f'<div class="kpi-sub">{stats.candidates_tested} candidates tested</div></div>'

            f'<div class="kpi-card"><div class="kpi-label">Backtracks</div>'
            f'<div class="kpi-value mono">{stats.backtracks}</div>'
            f'<div class="kpi-sub">{stats.forward_check_prunings} forward-check prunings</div></div>'

            f'<div class="kpi-card"><div class="kpi-label">Execution Time</div>'
            f'<div class="kpi-value mono">{stats.execution_time_ms:.2f} ms</div>'
            f'<div class="kpi-sub">Status: {_esc(res.status)}</div></div>'
            f'</div>'
        )

        # Weekly Timetable Grid Visualization
        _html(
            '<div class="section-heading" style="margin-top:0.6rem;">'
            '<h2>Weekly Timetable Grid</h2>'
            '<span>Color-coded by subject · Includes multi-period LAB badges & per-session BBN scores</span>'
            '</div>'
        )

        groups = [g["id"] for g in (prepared.get("groups") or [])]
        if not groups:
            groups = sorted({a.student_group for a in res.timetable})

        view_mode = st.radio(
            "Filter Weekly Grid By:",
            options=["Student Group (Section)", "Faculty Member", "Classroom / Laboratory", "Master Combined Grid"],
            horizontal=True,
        )

        if view_mode == "Student Group (Section)" and groups:
            group_tabs = st.tabs([f"Section {gid}" for gid in groups])
            for g_tab, gid in zip(group_tabs, groups):
                with g_tab:
                    _render_visual_timetable_grid(res.timetable, slots, bbn_details, filter_by="group", filter_value=gid)
                    with st.expander(f"Plain Table View ({gid})", expanded=False):
                        grid_df = build_weekly_grid_dataframe(res.timetable, slots, filter_by="group", filter_value=gid)
                        st.dataframe(grid_df, hide_index=True, **_full_width_kwargs())

        elif view_mode == "Faculty Member":
            fac_list = prepared.get("faculty") or []
            fac_options = [f["id"] for f in fac_list]
            fac_labels = {f["id"]: f"{f.get('name', f['id'])} ({f['id']})" for f in fac_list}
            selected_fac = st.selectbox("Select Faculty Member:", options=fac_options, format_func=lambda x: fac_labels.get(x, x))
            if selected_fac:
                _render_visual_timetable_grid(res.timetable, slots, bbn_details, filter_by="faculty", filter_value=selected_fac)
                with st.expander(f"Plain Table View ({selected_fac})", expanded=False):
                    grid_df = build_weekly_grid_dataframe(res.timetable, slots, filter_by="faculty", filter_value=selected_fac)
                    st.dataframe(grid_df, hide_index=True, **_full_width_kwargs())

        elif view_mode == "Classroom / Laboratory":
            room_list = prepared.get("rooms") or []
            room_options = [r["id"] for r in room_list]
            room_labels = {r["id"]: f"{r.get('name', r['id'])} ({r['id']})" for r in room_list}
            selected_room = st.selectbox("Select Classroom / Laboratory:", options=room_options, format_func=lambda x: room_labels.get(x, x))
            if selected_room:
                _render_visual_timetable_grid(res.timetable, slots, bbn_details, filter_by="room", filter_value=selected_room)
                with st.expander(f"Plain Table View ({selected_room})", expanded=False):
                    grid_df = build_weekly_grid_dataframe(res.timetable, slots, filter_by="room", filter_value=selected_room)
                    st.dataframe(grid_df, hide_index=True, **_full_width_kwargs())

        else:
            _render_visual_timetable_grid(res.timetable, slots, bbn_details, filter_by="all", filter_value=None)
            with st.expander("Plain Combined Table View", expanded=False):
                grid_df = build_weekly_grid_dataframe(res.timetable, slots, filter_by="all", filter_value=None)
                st.dataframe(grid_df, hide_index=True, **_full_width_kwargs())

        # Per-session BBN score breakdown & export
        _html(
            '<div class="section-heading" style="margin-top:0.8rem;">'
            '<h2>Per-Session BBN Scores & Export</h2>'
            f'<span>Average BBN Slot Quality Score: <strong>{avg_bbn_score:.4f}</strong> across {len(res.timetable)} session(s)</span>'
            '</div>'
        )

        master_df = build_master_schedule_dataframe(
            res.timetable, slots, include_bbn_scores=True, bbn_model=eval_model
        )

        # Sleek visual BBN score bar card
        score_bars: List[str] = []
        for _, row in master_df.iterrows():
            sc_val = float(row["BBN_Score"])
            sb_bg, sb_ink, _ = _score_badge_style(sc_val)
            bar_color = "#0D9488" if sc_val >= 0.80 else ("#D97706" if sc_val >= 0.60 else "#E11D48")
            label = f"{row['Day'][:3]} P{row['Period']} · {row['Subject_ID']} ({row['Student_Group']})"
            ev = f"{row['Time_Of_Day']} · {row['Session_Type']} · grp:{row['Group_Load']} · fac:{row['Faculty_Load']}"
            score_bars.append(
                f'<div class="bar-row">'
                f'<div class="bar-meta">'
                f'<span class="bar-name">{_esc(label)} <span style="color:#64748B; font-weight:400; font-size:0.75rem;">— {_esc(ev)}</span></span>'
                f'<span class="tt-score-pill" style="background:{sb_bg}; color:{sb_ink};">{sc_val:.4f}</span>'
                f'</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{sc_val * 100:.1f}%; background:{bar_color};"></div></div>'
                f'</div>'
            )
        with st.expander("Visual Per-Session BBN Score Bars", expanded=True):
            _html(f'<div style="padding:0.25rem 0.1rem;">{"".join(score_bars)}</div>')

        st.dataframe(master_df, hide_index=True, **_full_width_kwargs())

        dl_col, _ = st.columns([1.4, 2.6])
        with dl_col:
            csv_bytes = export_timetable_to_csv(outcome).encode("utf-8")
            st.download_button(
                label="Download Timetable CSV (generated_timetable.csv)",
                data=csv_bytes,
                file_name="generated_timetable.csv",
                mime="text/csv",
                type="primary",
                **_full_width_kwargs(),
            )

        with st.expander("View BBN Network Structure & Conditional Probability Tables (CPTs)", expanded=outcome.use_bbn):
            pref_src = BBN_MODE_HEURISTIC if outcome.bbn_model_source == BBN_MODE_HEURISTIC else BBN_MODE_TRAINED
            _render_bbn_network_and_cpts(show_calculator=False, preferred_model_source=pref_src)


def _render_generate_timetable(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Generate & Compare Timetable</h2>'
        '<span>Run validation gate, CSP backtracking search, optional BBN slot ranking (Heuristic or Trained), and final audit</span>'
        '</div>'
    )

    if manager.bbn_mode == BBN_MODE_TRAINED:
        mode_badge = '<span style="background:#CCFBF1; color:#0F766E; font-weight:700; padding:0.18rem 0.6rem; border-radius:999px; font-size:0.78rem;">CSP + Data-Trained BBN</span>'
    elif manager.bbn_mode == BBN_MODE_HEURISTIC:
        mode_badge = '<span style="background:#FEF3C7; color:#92400E; font-weight:700; padding:0.18rem 0.6rem; border-radius:999px; font-size:0.78rem;">CSP + Original Heuristic BBN</span>'
    else:
        mode_badge = '<span style="background:#EEF2FF; color:#3730A3; font-weight:700; padding:0.18rem 0.6rem; border-radius:999px; font-size:0.78rem;">CSP Only (BBN Off)</span>'

    _html(
        f'<div class="ui-card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.75rem; padding:0.9rem 1.2rem;">'
        f'<div><div style="font-weight:700; font-size:0.92rem; color:#0F172A;">Active Solver Configuration</div>'
        f'<div style="font-size:0.8rem; color:#64748B;">Toggle <strong>Use BBN slot ranking</strong> and choose <em>Data-Trained</em> or <em>Original Heuristic</em> in the left sidebar.</div></div>'
        f'<div style="display:flex; gap:0.5rem; align-items:center; flex-wrap:wrap;">'
        f'{mode_badge}'
        f'<span class="chip mono">Max Nodes: {int(manager.store.get("max_nodes", 50_000)):,}</span>'
        f'</div></div>'
    )

    has_subjects = bool(manager.raw_data.get("subjects"))
    if not has_subjects:
        _html(
            '<div class="empty-state-card" style="padding:1.35rem 1.25rem; text-align:left; border-style:solid; border-color:#FDE68A; background:#FFFBEB;">'
            '<div style="font-weight:800; font-size:0.95rem; color:#78350F; margin-bottom:0.25rem;">'
            'Timetable Generation Disabled — No Subjects Available</div>'
            '<div style="font-size:0.84rem; color:#92400E;">'
            'No subjects or laboratory courses are currently configured in the active dataset. '
            'Add at least one subject under <strong>Subjects &amp; Faculty</strong> or click <strong>Load Sample Data</strong> in the left sidebar.'
            '</div></div>'
        )

    button_label = (
        "Regenerate Timetable (Configuration Updated)"
        if manager.is_result_outdated() or manager.last_outcome is not None
        else "Generate Timetable"
    )

    btn_col1, btn_col2 = st.columns([2, 1.45])
    with btn_col1:
        if st.button(button_label, type="primary", disabled=not has_subjects, **_full_width_kwargs()):
            with st.spinner("Validating inputs and running constraint-satisfaction backtracking solver..."):
                manager.generate_or_regenerate_timetable()
            st.rerun()
    with btn_col2:
        if st.button("Compare All 3 Modes Side-by-Side", disabled=not has_subjects, **_full_width_kwargs()):
            with st.spinner("Benchmarking CSP Only vs. Heuristic BBN vs. Data-Trained BBN..."):
                max_n = int(manager.store.get("max_nodes", 50_000))
                fc = bool(manager.store.get("enable_forward_checking", True))
                cur_sig = manager.dataset_signature()
                ok_tr, tr_m, err_tr = get_trained_bbn_status(DEFAULT_TRAINED_MODEL_PATH)
                if not ok_tr or tr_m is None:
                    manager.store["comparison_snapshot"] = {
                        "ok": False,
                        "msg": f"Trained BBN artifact unavailable: {err_tr}",
                        "config_signature": cur_sig,
                    }
                    manager.store["comparison_signature"] = cur_sig
                else:
                    comp = compare_scheduling_modes(
                        raw_data=manager.raw_data,
                        dataset_label="Active Dataset",
                        trained_model=tr_m,
                        max_nodes=max_n,
                        enable_forward_checking=fc,
                    )
                    modes = comp["modes"]
                    if all(modes[m]["is_valid_and_successful"] for m in (BBN_MODE_CSP_ONLY, BBN_MODE_HEURISTIC, BBN_MODE_TRAINED)):
                        manager.store["comparison_snapshot"] = {
                            "ok": True,
                            "modes": modes,
                            "note": comp["reference_scoring_note"],
                            "avg_base": modes[BBN_MODE_CSP_ONLY]["shared_trained_ref_avg_score"],
                            "avg_bbn": modes[BBN_MODE_TRAINED]["shared_trained_ref_avg_score"],
                            "config_signature": cur_sig,
                        }
                        manager.store["comparison_signature"] = cur_sig
                    else:
                        failed_m = next(m for m in modes if not modes[m]["is_valid_and_successful"])
                        manager.store["comparison_snapshot"] = {
                            "ok": False,
                            "msg": f"Mode '{failed_m}' failed with status {modes[failed_m]['status_code']}.",
                            "config_signature": cur_sig,
                        }
                        manager.store["comparison_signature"] = cur_sig

    snap = manager.store.get("comparison_snapshot")
    if snap:
        if manager.is_comparison_outdated():
            st.warning(
                "Previous **3-Mode Comparison** results are outdated because the active dataset or solver configuration changed. "
                "Click **Compare All 3 Modes Side-by-Side** to recompute on the updated dataset."
            )
        elif snap.get("ok") and "modes" in snap:
            modes = snap["modes"]
            m_csp = modes[BBN_MODE_CSP_ONLY]
            m_heu = modes[BBN_MODE_HEURISTIC]
            m_trn = modes[BBN_MODE_TRAINED]
            _html(
                f'<div class="cmp-grid">'
                f'<div class="cmp-card">'
                f'<div class="kpi-label">1. CSP Only (BBN Off)</div>'
                f'<div class="kpi-value mono" style="margin:0.25rem 0;">{m_csp["shared_trained_ref_avg_score"]:.4f}</div>'
                f'<div class="kpi-sub">0 conflicts · {m_csp["afternoon_sessions"]} aft P4+ · {m_csp["morning_sessions"]} morn · {m_csp["execution_time_ms"]:.1f} ms</div></div>'
                f'<div class="cmp-card">'
                f'<div class="kpi-label" style="color:#B45309;">2. CSP + Heuristic BBN</div>'
                f'<div class="kpi-value mono" style="color:#B45309; margin:0.25rem 0;">{m_heu["shared_trained_ref_avg_score"]:.4f}</div>'
                f'<div class="kpi-sub">0 conflicts · {m_heu["afternoon_sessions"]} aft P4+ · {m_heu["morning_sessions"]} morn · {m_heu["execution_time_ms"]:.1f} ms</div></div>'
                f'<div class="cmp-card winner">'
                f'<div class="kpi-label" style="color:#0F766E;">3. CSP + Data-Trained BBN</div>'
                f'<div class="kpi-value mono" style="color:#0F766E; margin:0.25rem 0;">{m_trn["shared_trained_ref_avg_score"]:.4f}</div>'
                f'<div class="kpi-sub">0 conflicts · {m_trn["afternoon_sessions"]} aft P4+ · {m_trn["morning_sessions"]} morn · {m_trn["execution_time_ms"]:.1f} ms</div></div>'
                f'</div>'
            )
            detail_rows = []
            for m_key, m_title in (
                (BBN_MODE_CSP_ONLY, "CSP Only"),
                (BBN_MODE_HEURISTIC, "CSP + Heuristic BBN"),
                (BBN_MODE_TRAINED, "CSP + Trained BBN"),
            ):
                r = modes[m_key]
                detail_rows.append(
                    f"<tr>"
                    f"<td><strong>{m_title}</strong></td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['hard_constraint_violations']}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['scheduled_sessions']}/{r['required_sessions']}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['morning_sessions']} / {r['midday_sessions']} / {r['afternoon_sessions']}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['max_group_daily_periods']} / {r['max_faculty_daily_periods']}</td>"
                    f"<td style='font-family:JetBrains Mono,monospace; font-weight:700; color:#0F766E;'>{r['shared_trained_ref_avg_score']:.4f} (min {r['shared_trained_ref_min_score']:.4f})</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['shared_heuristic_ref_avg_score']:.4f} (min {r['shared_heuristic_ref_min_score']:.4f})</td>"
                    f"<td style='font-family:JetBrains Mono,monospace;'>{r['nodes_explored']} / {r['backtracks']}</td>"
                    f"</tr>"
                )
            _render_heatbar_table(
                ["Scheduling Mode", "Conflicts", "Sessions", "Morn / Mid / Aft", "Max Daily (Grp/Fac)", "Trained Ref Score", "Heuristic Ref Score", "Nodes / BT"],
                detail_rows,
            )
            st.caption(snap.get("note", ""))
        else:
            st.warning(f"Comparison unavailable for current configuration: {snap.get('msg')}")

    if manager.last_outcome is not None:
        st.markdown("---")
        _render_outcome_banners_and_grids(manager, manager.last_outcome)


def _render_results_and_downloads(manager: TimetableSessionStateManager) -> None:
    _html(
        '<div class="section-heading">'
        '<h2>Results, Statistics & Exports</h2>'
        '<span>Inspect weekly timetable grids, per-session BBN scores, and download CSV</span>'
        '</div>'
    )
    if manager.last_outcome is None:
        _html(
            '<div class="ui-card" style="text-align:center; padding:2.4rem 1.5rem;">'
            '<div style="font-size:1.1rem; font-weight:700; color:#0F172A; margin-bottom:0.35rem;">No timetable generated yet</div>'
            '<div style="font-size:0.86rem; color:#64748B;">Navigate to <strong>Generate Timetable</strong> in the sidebar to run the solver and view your schedule.</div>'
            '</div>'
        )
        return

    _render_outcome_banners_and_grids(manager, manager.last_outcome)


def main() -> None:
    """Main entry point for `streamlit run app.py`."""
    if st is None:
        raise RuntimeError(
            "Streamlit is required to launch the web UI. Install with `pip install -r requirements.txt` "
            "and run `streamlit run app.py`."
        )

    st.set_page_config(
        page_title="Smart College Timetable Generator",
        page_icon="📅",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    manager = TimetableSessionStateManager(st.session_state)
    selected_section = _render_sidebar(manager)
    _render_header(manager)

    if selected_section == "Dashboard":
        _render_dashboard(manager)
    elif selected_section == "Timetable Configuration":
        _render_timetable_configuration(manager)
    elif selected_section == "Subjects and Faculty":
        _render_subjects_and_faculty(manager)
    elif selected_section == "Rooms and Laboratories":
        _render_rooms_and_laboratories(manager)
    elif selected_section == "Bayesian Network (BBN)":
        _render_bbn_page(manager)
    elif selected_section == "BBN Model Training & Evaluation":
        _render_bbn_training_and_evaluation(manager)
    elif selected_section == "Generate Timetable":
        _render_generate_timetable(manager)
    elif selected_section == "Results and Downloads":
        _render_results_and_downloads(manager)


if __name__ == "__main__":
    main()
