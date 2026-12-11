# Smart College Timetable Generator

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-college-timetable-generator.streamlit.app/)

**Live Web App:** https://smart-college-timetable-generator.streamlit.app/

An interactive **Python + Streamlit** web application that automates college timetable generation by (edited) combining two Artificial Intelligence algorithms:

1. **Constraint Satisfaction Problem (CSP) with Recursive Backtracking, MCV/LCV Heuristics, and Forward Checking** (`scheduler.py`, `constraints.py`) — strictly enforces all **hard constraints**.
2. **Bayesian Belief Network (BBN)** (`bbn.py`) — models **soft scheduling preferences** in plain Python (no extra libraries) and ranks valid candidate time slots from highest to lowest comfort probability during backtracking search.

---

## Key Features

- **Conflict-Free Hard-Constraint Scheduling (CSP):** Enforces faculty availability, zero faculty/room/student-group clashes, room type & capacity matching, required equipment/resources, and consecutive periods for multi-period laboratory sessions.
- **Probabilistic Soft-Preference Ranking (BBN):** Toggle **"Use BBN slot ranking"** in the sidebar to rank valid candidate slots using $P(\text{SlotQuality} = \text{good} \mid \text{evidence})$ computed from the current partial timetable.
- **Independent Post-Scheduling Audit:** Every generated schedule is independently verified by `constraints.validate_timetable()` before being displayed or exported.
- **Modern Interactive Web Interface (`app.py`):**
  - Editorial light theme with high-contrast dark slate sidebar navigation and live hero status badges
  - **Overview Dashboard** with KPI cards, live input validation banner, subject allocation & faculty load bars, and quick-action navigation
  - **Slots & Groups / Subjects & Faculty / Rooms & Labs** featuring a visual Day × Period slot grid, subject cards with resource chips, a **Faculty Availability Matrix** heatmap (`✓` / `–`), facility cards, and custom JSON upload
  - Dedicated **Bayesian Network (BBN)** page with a self-contained inline **vector SVG DAG diagram**, an **interactive live "What-If" Slot Score Calculator** (displaying all 4 marginalization terms), and **heatbar Conditional Probability Tables (CPTs)**
  - **Generate Timetable** with one-click **Compare CSP vs. BBN Side-by-Side** benchmarking and instant outdated-schedule detection whenever inputs or **"Use BBN slot ranking"** change
  - **Color-coded Weekly Timetable Grids** (filterable by Student Group, Faculty, Room, or Master Combined) displaying consecutive **`LAB 1/2` / `LAB 2/2`** badges, per-session BBN score pills, horizontal score bars, detailed table, and verified CSV export

---

## Bayesian Belief Network (BBN) Architecture

```mermaid
flowchart LR
    T["TimeOfDay<br/>(morning, midday, afternoon)"] --> SC["StudentComfort<br/>[Hidden: high, low]"]
    S["SessionType<br/>(lecture, lab)"] --> SC
    G["GroupLoad<br/>(light, medium, heavy)"] --> SC
    F["FacultyLoad<br/>(light, medium, heavy)"] --> FC["FacultyComfort<br/>[Hidden: high, low]"]
    SC --> SQ["SlotQuality<br/>[Output: good, poor]"]
    FC --> SQ
```

### Node Definitions

| Layer | Node | States | Meaning |
|---|---|---|---|
| **Evidence** | `TimeOfDay` | `morning`, `midday`, `afternoon` | Periods 1–2 (`morning`), Period 3 (`midday`), Periods 4+ (`afternoon`) |
| **Evidence** | `SessionType` | `lecture`, `lab` | Classroom lecture vs. practical laboratory session |
| **Evidence** | `GroupLoad` | `light`, `medium`, `heavy` | Periods student group already has that day: 0–1 (`light`), 2 (`medium`), 3+ (`heavy`) |
| **Evidence** | `FacultyLoad` | `light`, `medium`, `heavy` | Periods faculty member already has that day: 0–1 (`light`), 2 (`medium`), 3+ (`heavy`) |
| **Hidden** | `StudentComfort` | `high`, `low` | Depends on `(TimeOfDay, SessionType, GroupLoad)` |
| **Hidden** | `FacultyComfort` | `high`, `low` | Depends on `FacultyLoad` |
| **Output** | `SlotQuality` | `good`, `poor` | Depends on `(StudentComfort, FacultyComfort)` |

> **Note on Probabilities:** All Conditional Probability Tables (CPTs) in `bbn.py` are heuristic domain assumptions based on academic scheduling intuition — they are **not** learned from historical data.

### Exact Inference Formula

For each candidate slot, we compute $P(\text{SlotQuality} = \text{good} \mid \text{evidence})$ by summing over all 4 combinations of the hidden nodes:

$$P(\text{SlotQuality}=\text{good} \mid t, s, g, f) = \sum_{sc \in \{\text{high}, \text{low}\}} \sum_{fc \in \{\text{high}, \text{low}\}} P(\text{good} \mid sc, fc) \cdot P(sc \mid t, s, g) \cdot P(fc \mid f)$$

- **Multi-period labs:** The score is computed for each occupied period and averaged across all occupied periods.
- **Worked comparison:**
  - Light-load morning lecture (`morning, lecture, light, light`): **$0.8822$**
  - Heavy-load afternoon lecture (`afternoon, lecture, heavy, heavy`): **$0.3282$**

### Results on Default Dataset (`data/sample_data.json`)

| Mode | Hard Conflicts | Sessions | Avg BBN Score | Min Session Score | Afternoon (P4) Sessions |
|---|---:|---:|---:|---:|---:|
| CSP Backtracking Only (`use_bbn=False`) | 0 | 12 / 12 | `0.7940` | `0.6690` | 6 *(4 lec + 2 lab)* |
| **CSP + BBN Slot Ranking (`use_bbn=True`)** | **0** | **12 / 12** | **`0.8494` (`+6.98%`)** | **`0.7674` (`+14.71%`)** | **0 *(100% eliminated)*** |

---

## How to Use the App

1. **Overview Dashboard:** Review live metrics from the default dataset (`data/sample_data.json`) or upload a custom JSON dataset in the sidebar.
2. **Configure Inputs *(Optional)*:** Use **Slots & Groups**, **Subjects & Faculty**, and **Rooms & Labs** to edit working periods, courses, lab durations, room capacities, or faculty availability.
3. **Explore the BBN:** Open **Bayesian Network (BBN)** to inspect the SVG DAG diagram, test scenarios live in the **Interactive Slot Score Calculator**, and browse all three heatbar CPT tables.
4. **Generate & Compare:** Open **Generate Timetable**, click **Compare CSP vs. BBN Side-by-Side**, toggle **Use BBN slot ranking** in the left sidebar (an outdated-schedule warning appears automatically), and click **Generate / Regenerate Timetable**.
5. **View Grids & Export CSV:** Filter the color-coded weekly timetable grid by Student Group, Faculty, Room, or Master view, inspect per-session BBN score bars, and click **Download Timetable CSV**.

---

## Project Structure

```text
smart_college_timetable/
├── .streamlit/
│   └── config.toml                   # Streamlit UI theme and headless server configuration
├── data/
│   └── sample_data.json              # Default realistic college scheduling dataset
├── tests/
│   ├── test_bbn.py                   # Unit & integration tests for BBN inference and ranking
│   ├── test_constraints.py           # Hard-constraint validation test suite
│   ├── test_frontend_integration.py  # End-to-end pipeline & session-state test suite
│   └── test_scheduler.py             # CSP backtracking & forward-checking test suite
├── app.py                            # Streamlit web application frontend
├── bbn.py                            # Plain-Python Bayesian Belief Network module
├── constraints.py                    # Authoritative hard-constraint validator & auditor
├── data.py                           # JSON loader, schema validation, and task normalization
├── scheduler.py                      # CSP recursive backtracking solver with optional slot_scorer
├── timetable_utils.py                # Pipeline orchestration, grids, and CSV export helpers
├── requirements.txt                  # Python dependencies (streamlit, pandas)
├── LICENSE                           # MIT License
└── README.md                         # Project documentation
```

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests (44 Tests)

```bash
python -m unittest discover -s tests -v
```

---

## Deploy Live on Streamlit Community Cloud

1. Open **[share.streamlit.io](https://share.streamlit.io)** and sign in with your GitHub account.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Select:
   - **Repository:** `Abdullahsaadsharief/Smart-College-Timetable-Generator`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy!** Streamlit Community Cloud installs `requirements.txt` automatically, launches the app at a public URL, and **auto-redeploys** whenever you push new commits to `main`.
