# Smart College Timetable Generator

An interactive **Python + Streamlit** web application that automates college timetable generation by combining two Artificial Intelligence algorithms:

1. **Constraint Satisfaction Problem (CSP) with Recursive Backtracking, MCV/LCV Heuristics, and Forward Checking** (`scheduler.py`, `constraints.py`) — strictly enforces all **hard constraints**.
2. **Bayesian Belief Network (BBN)** (`bbn.py`) — models **soft scheduling preferences** in plain Python (no extra libraries) and ranks valid candidate time slots from highest to lowest comfort probability during backtracking search.

---

## Key Features

- **Conflict-Free Hard-Constraint Scheduling (CSP):** Enforces faculty availability, zero faculty/room/student-group clashes, room type & capacity matching, required equipment/resources, and consecutive periods for multi-period laboratory sessions.
- **Probabilistic Soft-Preference Ranking (BBN):** Toggle **"Use BBN slot ranking"** in the sidebar to rank valid candidate slots using $P(\text{SlotQuality} = \text{good} \mid \text{evidence})$ computed from the current partial timetable.
- **Independent Post-Scheduling Audit:** Every generated schedule is independently verified by `constraints.validate_timetable()` before being displayed or exported.
- **Interactive Web Interface (`app.py`):**
  - Dynamic Dashboard with live input health checks
  - Editable Time Slots, Student Groups, Subjects, Faculty Availability, and Rooms/Labs (plus custom JSON upload)
  - Dedicated **Bayesian Network (BBN)** view displaying the DAG structure and all three Conditional Probability Tables (CPTs)
  - Per-session BBN scores, average BBN score, outdated-schedule detection on config/checkbox changes, weekly timetable grids, and CSV export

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

| Mode | Hard-Constraint Conflicts | Scheduled Sessions | Average BBN Slot Score |
|---|---:|---:|---:|
| CSP Backtracking Only (`use_bbn=False`) | 0 | 12 / 12 | `0.7940` |
| **CSP + BBN Slot Ranking (`use_bbn=True`)** | **0** | **12 / 12** | **`0.8494`** |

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
