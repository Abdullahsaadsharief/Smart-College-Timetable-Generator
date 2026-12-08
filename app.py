"""
app.py — Streamlit Frontend and Integration Module (Student 3)
Smart College Timetable Generator Using Constraint Satisfaction and Backtracking

Responsibilities implemented in this module:
1. Clean, modern Streamlit user interface organized into 6 logical views:
   - Dashboard (dynamic summary metrics & configuration overview)
   - Timetable Configuration (working days, time slots, and student groups)
   - Subjects and Faculty (subject requirements, lab settings, and faculty availability)
   - Rooms and Laboratories (classroom & laboratory capacities, types, resources, and slots)
   - Generate Timetable (pre-validation gate, backtracking execution, independent post-audit)
   - Results and Downloads (weekly timetable grid per student group / faculty / room,
     scheduling statistics, and CSV download)
2. Session-state management (`TimetableSessionStateManager`) that:
   - Preserves user edits across Streamlit widget reruns.
   - Detects when configuration changes make a previously generated timetable outdated.
   - Supports one-click 'Load Sample Data' and 'Regenerate Timetable' workflows.
3. Full integration with Student 1's `scheduler.py` and Student 2's `constraints.py`
   and `data.py` via `timetable_utils.py`.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, MutableMapping

import pandas as pd

try:
    import streamlit as st
except ImportError:  # Allows importing state controller in headless test environments
    st = None  # type: ignore[assignment]

from bbn import (
    BBN_EDGES,
    BBN_STRUCTURE,
    FACULTY_COMFORT_CPT,
    SLOT_QUALITY_CPT,
    STUDENT_COMFORT_CPT,
    evaluate_timetable_sessions,
)
from constraints import validate_input_data
from data import load_sample_data
from timetable_utils import (
    CANONICAL_DAY_ORDER,
    PipelineExecutionOutcome,
    build_master_schedule_dataframe,
    build_weekly_grid_dataframe,
    compute_config_signature,
    compute_dashboard_metrics,
    export_timetable_to_csv,
    run_scheduling_pipeline,
)


# ============================================================================
# Session-State Controller (Testable Both in Streamlit and Headless Unit Tests)
# ============================================================================

class TimetableSessionStateManager:
    """
    Manages the frontend's configuration and result state inside `st.session_state`
    (or any dictionary-like mapping during automated testing).

    Guarantees:
    - User configuration edits persist across Streamlit reruns.
    - Modifying any slot, group, room, faculty, or subject marks the previous
      timetable result as outdated (`is_result_outdated() == True`) so an old
      timetable is never mistaken for a freshly generated one.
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
        if "active_section" not in self.store:
            self.store["active_section"] = "Dashboard"

    @property
    def use_bbn(self) -> bool:
        return bool(self.store.get("use_bbn", False))

    def set_use_bbn(self, enabled: bool) -> None:
        """Toggles BBN slot ranking; changes `current_signature()` so prior results become outdated."""
        self.store["use_bbn"] = bool(enabled)

    @property
    def raw_data(self) -> Dict[str, Any]:
        return self.store["raw_data"]

    @property
    def last_outcome(self) -> Optional[PipelineExecutionOutcome]:
        return self.store.get("last_outcome")

    def current_signature(self) -> str:
        return compute_config_signature(
            self.raw_data,
            use_bbn=bool(self.store.get("use_bbn", False)),
        )

    def is_result_outdated(self) -> bool:
        """
        Returns True if a timetable was previously generated, but the user has
        since modified the configuration inputs.
        """
        last_sig = self.store.get("last_generated_signature", "")
        if not last_sig or self.last_outcome is None:
            return False
        return last_sig != self.current_signature()

    def load_sample_dataset(self) -> Dict[str, Any]:
        """Reloads `data/sample_data.json` into session state and clears stale results."""
        sample = copy.deepcopy(load_sample_data())
        self.store["raw_data"] = sample
        self.store["last_outcome"] = None
        self.store["last_generated_signature"] = ""
        return sample

    def load_custom_dataset(self, custom_data: Dict[str, Any]) -> None:
        """Replaces active configuration with a user-supplied JSON dictionary."""
        self.store["raw_data"] = copy.deepcopy(custom_data)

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

    def remove_slot(self, slot_id: str) -> None:
        target = slot_id.strip()
        self.raw_data["slots"] = [
            s for s in (self.raw_data.get("slots") or [])
            if str(s.get("id") or s.get("slot_id") or "").strip() != target
        ]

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
            "use_bbn": bool(self.store.get("use_bbn", False)),
        }
        if custom_scheduler_fn is not None:
            kwargs["scheduler_fn"] = custom_scheduler_fn
        if custom_timetable_validator_fn is not None:
            kwargs["timetable_validator_fn"] = custom_timetable_validator_fn

        outcome = run_scheduling_pipeline(**kwargs)
        self.store["last_outcome"] = outcome
        self.store["last_generated_signature"] = outcome.config_signature
        return outcome


# ============================================================================
# Streamlit UI Section Renderers
# ============================================================================

def _render_header(manager: TimetableSessionStateManager) -> None:
    st.title("Smart College Timetable Generator")
    st.subheader(
        "Automated Academic Scheduling Using Constraint Satisfaction and Backtracking"
    )
    st.markdown(
        "Automatically assigns subjects, lectures, and multi-period laboratory sessions "
        "to working days, time slots, faculty members, classrooms, and laboratories while "
        "enforcing faculty availability, room capacity, student-group clash prevention, "
        "and consecutive laboratory period constraints."
    )

    if manager.is_result_outdated():
        st.warning(
            "Configuration inputs have been modified since the last timetable was generated. "
            "Go to **Generate Timetable** and click **Regenerate Timetable** to compute an "
            "updated schedule."
        )


def _render_sidebar(manager: TimetableSessionStateManager) -> str:
    st.sidebar.header("Navigation")
    sections = [
        "Dashboard",
        "Timetable Configuration",
        "Subjects and Faculty",
        "Rooms and Laboratories",
        "Bayesian Network (BBN)",
        "Generate Timetable",
        "Results and Downloads",
    ]
    selected = st.sidebar.radio(
        "Go to section:",
        options=sections,
        index=sections.index(manager.store.get("active_section", "Dashboard")),
    )
    manager.store["active_section"] = selected

    st.sidebar.markdown("---")
    st.sidebar.subheader("Dataset Controls")
    if st.sidebar.button("Load Sample Data", use_container_width=True):
        manager.load_sample_dataset()
        st.sidebar.success("Loaded default sample dataset (`data/sample_data.json`).")
        st.rerun()

    uploaded_file = st.sidebar.file_uploader("Upload Custom JSON Dataset", type=["json"])
    if uploaded_file is not None:
        try:
            content = json.loads(uploaded_file.getvalue().decode("utf-8"))
            if isinstance(content, dict):
                manager.load_custom_dataset(content)
                st.sidebar.success("Custom JSON dataset loaded into session state.")
            else:
                st.sidebar.error("Uploaded JSON must be a top-level object dictionary.")
        except Exception as exc:
            st.sidebar.error(f"Could not parse JSON file: {exc}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Solver Settings")
    manager.store["max_nodes"] = int(
        st.sidebar.number_input(
            "Max Search Nodes Limit",
            min_value=10,
            max_value=500_000,
            value=int(manager.store.get("max_nodes", 50_000)),
            step=1_000,
            help="Safeguard limit on recursive search nodes explored before stopping.",
        )
    )
    manager.store["enable_forward_checking"] = bool(
        st.sidebar.checkbox(
            "Enable Forward Checking",
            value=bool(manager.store.get("enable_forward_checking", True)),
            help="Prunes conflicting candidates from remaining tasks immediately after each tentative placement.",
        )
    )
    manager.store["use_bbn"] = bool(
        st.sidebar.checkbox(
            "Use BBN slot ranking",
            value=bool(manager.store.get("use_bbn", False)),
            help=(
                "Ranks valid candidate time slots during backtracking using P(SlotQuality=good | evidence) "
                "from the Bayesian Belief Network (`bbn.py`)."
            ),
        )
    )

    return selected


def _render_dashboard(manager: TimetableSessionStateManager) -> None:
    st.header("Scheduling Configuration Dashboard")
    metrics = compute_dashboard_metrics(manager.raw_data)

    col1, col2, col3 = st.columns(3)
    col1.metric("Subjects", metrics["total_subjects"])
    col2.metric("Faculty Members", metrics["total_faculty"])
    col3.metric(
        "Total Rooms",
        metrics["total_rooms"],
        f"{metrics['classrooms_count']} Classrooms, {metrics['labs_count']} Labs",
    )

    col4, col5, col6 = st.columns(3)
    col4.metric("Required Weekly Sessions", metrics["total_weekly_sessions"])
    col5.metric("Laboratory Sessions", metrics["lab_sessions_count"])
    col6.metric(
        "Available Time Slots",
        metrics["total_slots"],
        f"{metrics['working_days_count']} Working Days",
    )

    st.markdown("### Live Input Validation Health Check")
    report = validate_input_data(manager.raw_data)
    if report.is_valid:
        st.success(
            f"All configuration inputs are valid ({metrics['total_weekly_sessions']} weekly sessions "
            f"requiring {metrics['total_required_periods']} total periods across "
            f"{metrics['total_groups']} student group(s))."
        )
    else:
        st.error(f"Detected {len(report.issues)} configuration issue(s):")
        for issue in report.issues:
            st.warning(f"**[{issue.code}]** ({issue.category}): {issue.message}")


def _render_timetable_configuration(manager: TimetableSessionStateManager) -> None:
    st.header("Timetable Configuration: Time Slots & Student Groups")

    tab_slots, tab_groups = st.tabs(["Available Time Slots", "Student Groups / Sections"])

    with tab_slots:
        st.subheader("Configured Time Slots")
        slots = manager.raw_data.get("slots") or []
        if slots:
            st.dataframe(pd.DataFrame(slots), use_container_width=True)
        else:
            st.info("No time slots configured. Add slots below or click 'Load Sample Data'.")

        with st.expander("Add or Update Time Slot", expanded=False):
            with st.form("add_slot_form"):
                c1, c2, c3 = st.columns(3)
                slot_id = c1.text_input("Slot ID (e.g., THU_1)", value="THU_1")
                day = c2.selectbox("Working Day", options=CANONICAL_DAY_ORDER[:6], index=3)
                period = c3.number_input("Period Number", min_value=1, max_value=12, value=1, step=1)
                c4, c5 = st.columns(2)
                start_time = c4.text_input("Start Time (HH:MM)", value="09:00")
                end_time = c5.text_input("End Time (HH:MM)", value="10:00")
                submitted = st.form_submit_button("Save Time Slot")
                if submitted:
                    if not slot_id.strip():
                        st.error("Slot ID cannot be empty.")
                    else:
                        manager.add_or_update_slot(slot_id, day, int(period), start_time, end_time)
                        st.success(f"Saved time slot '{slot_id.strip()}'.")
                        st.rerun()

    with tab_groups:
        st.subheader("Configured Student Groups")
        groups = manager.raw_data.get("groups") or []
        if groups:
            st.dataframe(pd.DataFrame(groups), use_container_width=True)
        else:
            st.info("No student groups configured.")

        with st.expander("Add or Update Student Group", expanded=False):
            with st.form("add_group_form"):
                g1, g2, g3 = st.columns(3)
                group_id = g1.text_input("Group ID (e.g., CSE_3A)", value="CSE_3A")
                group_name = g2.text_input("Group Name", value="CSE Semester 3 - Section A")
                group_size = g3.number_input("Student Count / Size", min_value=1, max_value=500, value=55, step=1)
                if st.form_submit_button("Save Student Group"):
                    if not group_id.strip():
                        st.error("Group ID cannot be empty.")
                    else:
                        manager.add_or_update_group(group_id, group_name, int(group_size))
                        st.success(f"Saved student group '{group_id.strip()}'.")
                        st.rerun()


def _render_subjects_and_faculty(manager: TimetableSessionStateManager) -> None:
    st.header("Subjects and Faculty Management")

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

    tab_subjects, tab_faculty = st.tabs(["Subjects & Lab Requirements", "Faculty Availability"])

    with tab_subjects:
        st.subheader("Current Subjects & Weekly Requirements")
        subjects = manager.raw_data.get("subjects") or []
        if subjects:
            st.dataframe(pd.DataFrame(subjects), use_container_width=True)
        else:
            st.info("No subjects configured.")

        with st.expander("Add or Update Subject / Laboratory Course", expanded=False):
            with st.form("subject_form"):
                c1, c2 = st.columns(2)
                sub_id = c1.text_input("Subject ID (e.g., DSA, DSA_LAB)", value="CN")
                sub_name = c2.text_input("Subject Name", value="Computer Networks")

                c3, c4, c5 = st.columns(3)
                fac_id = c3.selectbox(
                    "Assigned Faculty ID",
                    options=all_faculty_ids if all_faculty_ids else ["FAC_01"],
                )
                grp_id = c4.selectbox(
                    "Student Group",
                    options=all_group_ids if all_group_ids else ["CSE_3A"],
                )
                room_type = c5.selectbox("Required Room Type", options=["classroom", "lab"])

                c6, c7, c8 = st.columns(3)
                weekly_sessions = c6.number_input("Weekly Sessions", min_value=1, max_value=15, value=3, step=1)
                duration = c7.number_input(
                    "Session Duration (Consecutive Periods)", min_value=1, max_value=4, value=1, step=1
                )
                req_cap = c8.number_input("Required Seating Capacity", min_value=1, max_value=300, value=50, step=5)

                req_res_str = st.text_input(
                    "Required Equipment / Resources (comma-separated, e.g., projector, computers)",
                    value="projector",
                )
                if st.form_submit_button("Save Subject"):
                    res_list = [r.strip() for r in req_res_str.split(",") if r.strip()]
                    manager.add_or_update_subject(
                        subject_id=sub_id,
                        name=sub_name,
                        faculty_id=fac_id,
                        group_id=grp_id,
                        weekly_sessions=int(weekly_sessions),
                        duration=int(duration),
                        room_type=room_type,
                        required_capacity=int(req_cap),
                        required_resources=res_list,
                    )
                    st.success(f"Saved subject '{sub_id.strip()}'.")
                    st.rerun()

    with tab_faculty:
        st.subheader("Faculty Members & Available Time Slots")
        faculty_list = manager.raw_data.get("faculty") or []
        if faculty_list:
            st.dataframe(pd.DataFrame(faculty_list), use_container_width=True)
        else:
            st.info("No faculty members configured.")

        with st.expander("Add or Update Faculty Availability", expanded=False):
            with st.form("faculty_form"):
                f1, f2, f3 = st.columns(3)
                fid = f1.text_input("Faculty ID", value="FAC_01")
                fname = f2.text_input("Faculty Name", value="Dr. Ananya Rao")
                fdept = f3.text_input("Department", value="CSE")
                avail_slots = st.multiselect(
                    "Available Time Slots",
                    options=all_slot_ids,
                    default=all_slot_ids,
                )
                if st.form_submit_button("Save Faculty Member"):
                    manager.add_or_update_faculty(fid, fname, avail_slots, fdept)
                    st.success(f"Updated availability for faculty '{fid.strip()}'.")
                    st.rerun()


def _render_rooms_and_laboratories(manager: TimetableSessionStateManager) -> None:
    st.header("Classrooms and Laboratories Management")

    rooms = manager.raw_data.get("rooms") or []
    classrooms = [
        r for r in rooms
        if str(r.get("type") or r.get("room_type") or "classroom").strip().lower() == "classroom"
    ]
    labs = [
        r for r in rooms
        if str(r.get("type") or r.get("room_type") or "").strip().lower() in ("lab", "laboratory")
    ]

    col_c, col_l = st.columns(2)
    with col_c:
        st.subheader(f"Standard Classrooms ({len(classrooms)})")
        if classrooms:
            st.dataframe(pd.DataFrame(classrooms), use_container_width=True)
        else:
            st.info("No standard classrooms configured.")

    with col_l:
        st.subheader(f"Laboratories ({len(labs)})")
        if labs:
            st.dataframe(pd.DataFrame(labs), use_container_width=True)
        else:
            st.info("No laboratories configured.")

    all_slot_ids = [
        str(s.get("id") or s.get("slot_id") or "").strip()
        for s in (manager.raw_data.get("slots") or [])
        if s.get("id") or s.get("slot_id")
    ]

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
            avail_slots = st.multiselect(
                "Available Time Slots",
                options=all_slot_ids,
                default=all_slot_ids,
            )
            if st.form_submit_button("Save Room"):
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


def build_bbn_cpt_dataframes() -> Dict[str, pd.DataFrame]:
    """Converts the three BBN Conditional Probability Tables into readable DataFrames."""
    sc_rows = [
        {
            "TimeOfDay": tod,
            "SessionType": stype,
            "GroupLoad": gload,
            "P(StudentComfort = high)": probs["high"],
            "P(StudentComfort = low)": probs["low"],
        }
        for (tod, stype, gload), probs in STUDENT_COMFORT_CPT.items()
    ]
    fc_rows = [
        {
            "FacultyLoad": fload,
            "P(FacultyComfort = high)": probs["high"],
            "P(FacultyComfort = low)": probs["low"],
        }
        for fload, probs in FACULTY_COMFORT_CPT.items()
    ]
    sq_rows = [
        {
            "StudentComfort": sc,
            "FacultyComfort": fc,
            "P(SlotQuality = good)": probs["good"],
            "P(SlotQuality = poor)": probs["poor"],
        }
        for (sc, fc), probs in SLOT_QUALITY_CPT.items()
    ]
    return {
        "StudentComfort": pd.DataFrame(sc_rows),
        "FacultyComfort": pd.DataFrame(fc_rows),
        "SlotQuality": pd.DataFrame(sq_rows),
    }


def _render_bbn_network_and_cpts() -> None:
    """Renders the BBN DAG diagram, node metadata table, and all three CPT tables."""
    st.markdown(
        "**Note:** All Conditional Probability Tables (CPTs) below represent our own "
        "heuristic domain assumptions for academic scheduling preferences (not learned from historical data). "
        "CSP with backtracking strictly enforces all hard constraints; the BBN only ranks valid candidate slots."
    )

    dot_graph = """
    digraph BBN {
        rankdir=LR;
        node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];

        TimeOfDay [label="TimeOfDay\\n(morning, midday, afternoon)", fillcolor="#E3F2FD", color="#1E88E5"];
        SessionType [label="SessionType\\n(lecture, lab)", fillcolor="#E3F2FD", color="#1E88E5"];
        GroupLoad [label="GroupLoad\\n(light, medium, heavy)", fillcolor="#E3F2FD", color="#1E88E5"];
        FacultyLoad [label="FacultyLoad\\n(light, medium, heavy)", fillcolor="#E3F2FD", color="#1E88E5"];

        StudentComfort [label="StudentComfort\\n[Hidden: high, low]", fillcolor="#FFF8E1", color="#FB8C00"];
        FacultyComfort [label="FacultyComfort\\n[Hidden: high, low]", fillcolor="#FFF8E1", color="#FB8C00"];

        SlotQuality [label="SlotQuality\\n[Output: good, poor]", fillcolor="#E8F5E9", color="#43A047"];

        TimeOfDay -> StudentComfort;
        SessionType -> StudentComfort;
        GroupLoad -> StudentComfort;
        FacultyLoad -> FacultyComfort;
        StudentComfort -> SlotQuality;
        FacultyComfort -> SlotQuality;
    }
    """
    st.subheader("Bayesian Belief Network Structure (DAG)")
    st.graphviz_chart(dot_graph)

    edges_text = ", ".join(f"`{src} → {dst}`" for src, dst in BBN_EDGES)
    st.caption(f"Directed Edges: {edges_text}")
    st.dataframe(build_bbn_structure_dataframe(), use_container_width=True, hide_index=True)

    st.subheader("Conditional Probability Tables (CPTs)")
    cpts = build_bbn_cpt_dataframes()
    tab_sc, tab_fc, tab_sq = st.tabs(
        [
            "P(StudentComfort | TimeOfDay, SessionType, GroupLoad)",
            "P(FacultyComfort | FacultyLoad)",
            "P(SlotQuality | StudentComfort, FacultyComfort)",
        ]
    )
    with tab_sc:
        st.dataframe(cpts["StudentComfort"], use_container_width=True, hide_index=True)
    with tab_fc:
        st.dataframe(cpts["FacultyComfort"], use_container_width=True, hide_index=True)
    with tab_sq:
        st.dataframe(cpts["SlotQuality"], use_container_width=True, hide_index=True)


def _render_bbn_page(manager: TimetableSessionStateManager) -> None:
    st.header("Bayesian Belief Network (BBN) for Soft-Preference Slot Ranking")
    st.info(
        f"Current Sidebar Setting — **Use BBN slot ranking:** "
        f"`{'Enabled' if manager.use_bbn else 'Disabled'}`"
    )
    _render_bbn_network_and_cpts()


def _render_outcome_banners_and_grids(
    manager: TimetableSessionStateManager,
    outcome: PipelineExecutionOutcome,
) -> None:
    """
    Renders validation messages, scheduling statistics, weekly timetable grids,
    and CSV download controls for a `PipelineExecutionOutcome`.
    """
    if not outcome.is_valid_and_successful:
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
            st.info(
                "**Suggested Actions:**\n"
                + "\n".join(f"- {s}" for s in outcome.suggestions)
            )

        if outcome.schedule_result is not None:
            stats = outcome.schedule_result.statistics
            st.subheader("Search Attempt Statistics")
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Search Nodes Explored", stats.nodes_explored)
            s2.metric("Candidates Tested", stats.candidates_tested)
            s3.metric("Backtracks Performed", stats.backtracks)
            s4.metric("Execution Time", f"{stats.execution_time_ms:.2f} ms")
        return

    # Valid and independently verified timetable!
    st.success(f"**[VALIDATED TIMETABLE]** {outcome.user_message}")
    if outcome.timetable_audit_report is not None:
        st.caption(outcome.timetable_audit_report.summary)

    # 1. Scheduling & Validation Statistics
    res = outcome.schedule_result
    audit = outcome.timetable_audit_report
    if res is not None:
        stats = res.statistics
        st.subheader("Scheduling Engine & Validation Statistics")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Scheduling Status", res.status)
        m2.metric("Scheduled / Required Sessions", f"{len(res.timetable)} / {stats.tasks_count}")
        m3.metric("Final Timetable Conflicts", len(audit.issues) if audit else 0)
        m4.metric("Execution Time", f"{stats.execution_time_ms:.2f} ms")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Search Nodes Explored", stats.nodes_explored)
        m6.metric("Candidate Placements Tested", stats.candidates_tested)
        m7.metric("Backtracking Operations", stats.backtracks)
        m8.metric("Forward-Check Prunings", stats.forward_check_prunings)

        prepared_slots = (outcome.prepared_data or {}).get("slots") or []
        bbn_details, avg_bbn_score = evaluate_timetable_sessions(res.timetable, prepared_slots)
        session_scores = [d["bbn_score"] for d in bbn_details.values()] if bbn_details else [0.0]

        st.subheader("Bayesian Belief Network (BBN) Slot Quality Summary")
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("BBN Slot Ranking Mode", "Enabled" if outcome.use_bbn else "Disabled (CSP Default)")
        b2.metric("Average BBN Score", f"{avg_bbn_score:.4f}")
        b3.metric("Highest Session BBN Score", f"{max(session_scores):.4f}")
        b4.metric("Lowest Session BBN Score", f"{min(session_scores):.4f}")

    # 2. Weekly Timetable Grid Visualization
    st.subheader("Weekly Timetable Grid")
    prepared = outcome.prepared_data or {}
    slots = prepared.get("slots") or []
    groups = [g["id"] for g in (prepared.get("groups") or [])]
    if not groups and res is not None:
        groups = sorted({a.student_group for a in res.timetable})

    view_mode = st.radio(
        "Filter Weekly Grid By:",
        options=["Student Group (Section)", "Faculty Member", "Classroom / Laboratory", "Master Combined Grid"],
        horizontal=True,
    )

    if res is not None:
        if view_mode == "Student Group (Section)" and groups:
            group_tabs = st.tabs([f"Group: {gid}" for gid in groups])
            for g_tab, gid in zip(group_tabs, groups):
                with g_tab:
                    grid_df = build_weekly_grid_dataframe(
                        res.timetable, slots, filter_by="group", filter_value=gid
                    )
                    st.dataframe(grid_df, use_container_width=True, hide_index=True)

        elif view_mode == "Faculty Member":
            fac_list = prepared.get("faculty") or []
            fac_options = [f["id"] for f in fac_list]
            selected_fac = st.selectbox("Select Faculty Member:", options=fac_options)
            if selected_fac:
                grid_df = build_weekly_grid_dataframe(
                    res.timetable, slots, filter_by="faculty", filter_value=selected_fac
                )
                st.dataframe(grid_df, use_container_width=True, hide_index=True)

        elif view_mode == "Classroom / Laboratory":
            room_list = prepared.get("rooms") or []
            room_options = [r["id"] for r in room_list]
            selected_room = st.selectbox("Select Classroom / Laboratory:", options=room_options)
            if selected_room:
                grid_df = build_weekly_grid_dataframe(
                    res.timetable, slots, filter_by="room", filter_value=selected_room
                )
                st.dataframe(grid_df, use_container_width=True, hide_index=True)

        else:
            grid_df = build_weekly_grid_dataframe(
                res.timetable, slots, filter_by="all", filter_value=None
            )
            st.dataframe(grid_df, use_container_width=True, hide_index=True)

        # 3. Detailed Session Table (with Per-Session BBN Scores) & CSV Export
        st.subheader("Detailed Scheduled Sessions & Per-Session BBN Scores")
        master_df = build_master_schedule_dataframe(
            res.timetable, slots, include_bbn_scores=True
        )
        st.dataframe(master_df, use_container_width=True, hide_index=True)

        csv_bytes = export_timetable_to_csv(outcome).encode("utf-8")
        st.download_button(
            label="Download Timetable as CSV (generated_timetable.csv)",
            data=csv_bytes,
            file_name="generated_timetable.csv",
            mime="text/csv",
            type="primary",
        )

        # 4. BBN Network Structure & Conditional Probability Tables
        with st.expander("View BBN Network Structure & Conditional Probability Tables (CPTs)", expanded=outcome.use_bbn):
            _render_bbn_network_and_cpts()


def _render_generate_timetable(manager: TimetableSessionStateManager) -> None:
    st.header("Generate & Regenerate Timetable")
    st.markdown(
        "Click the button below to validate the current configuration, run the "
        "backtracking scheduling engine (`scheduler.py`), and verify the completed "
        "timetable against all hard constraints (`constraints.py`)."
    )
    st.caption(
        f"Active Ranking Mode: **{'Bayesian Belief Network (BBN) Slot Ranking' if manager.use_bbn else 'Standard CSP Heuristic (BBN Off)'}** "
        "(toggle **Use BBN slot ranking** in the left sidebar under *Solver Settings*)."
    )

    button_label = (
        "Regenerate Timetable (Configuration Updated)"
        if manager.is_result_outdated() or manager.last_outcome is not None
        else "Generate Timetable"
    )

    if st.button(button_label, type="primary", use_container_width=True):
        with st.spinner("Validating inputs and running constraint-satisfaction backtracking solver..."):
            manager.generate_or_regenerate_timetable()
        st.rerun()

    if manager.last_outcome is not None:
        st.markdown("---")
        _render_outcome_banners_and_grids(manager, manager.last_outcome)


def _render_results_and_downloads(manager: TimetableSessionStateManager) -> None:
    st.header("Results, Statistics & CSV Downloads")
    if manager.last_outcome is None:
        st.info(
            "No timetable has been generated in this session yet. "
            "Go to **Generate Timetable** and click **Generate Timetable**."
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
        layout="wide",
        initial_sidebar_state="expanded",
    )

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
    elif selected_section == "Generate Timetable":
        _render_generate_timetable(manager)
    elif selected_section == "Results and Downloads":
        _render_results_and_downloads(manager)


if __name__ == "__main__":
    main()