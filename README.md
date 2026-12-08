# Smart College Timetable Generator (CSP Backtracking + Bayesian Belief Network)

An automated college timetable scheduling web application built with **Python** and **Streamlit** combining two AI algorithms:

1. **Constraint Satisfaction Problem (CSP) with Recursive Backtracking, MCV/LCV Heuristics, and Forward Checking** (`scheduler.py`, `constraints.py`) — strictly enforces all **hard constraints** (faculty availability, zero faculty/room/student-group clashes, room type & seating capacity, equipment requirements, and consecutive periods for multi-period labs).
2. **Bayesian Belief Network (BBN)** (`bbn.py`) — models **soft scheduling preferences** across `TimeOfDay`, `SessionType`, `GroupLoad`, and `FacultyLoad` via hidden comfort nodes (`StudentComfort`, `FacultyComfort`) to compute `P(SlotQuality = good | evidence)` and rank valid candidate slots during backtracking search.

> **Note:** The Conditional Probability Tables (CPTs) in `bbn.py` represent heuristic domain assumptions for academic scheduling comfort, not parameters learned from historical data.

---

## Project Structure

```text
smart_college_timetable/
├── app.py               # Streamlit web UI (configuration, BBN visuals/CPTs, grids, CSV export)
├── bbn.py               # Plain-Python Bayesian Belief Network for soft-preference slot scoring
├── scheduler.py         # CSP backtracking solver with MCV, Forward Checking & optional slot_scorer
├── constraints.py       # Hard-constraint validation & independent post-scheduling audit
├── data.py              # JSON dataset loading, schema validation, and task normalization
├── timetable_utils.py   # End-to-end pipeline, configuration fingerprinting, grids & CSV export
├── requirements.txt     # Python dependencies (streamlit, pandas)
├── data/
│   └── sample_data.json # Default CSE Semester 3 dataset
└── tests/
    ├── test_bbn.py                  # Unit & integration tests for BBN inference and ranking
    ├── test_constraints.py          # Hard-constraint validation test suite
    ├── test_frontend_integration.py # End-to-end pipeline & UI state manager test suite
    └── test_scheduler.py            # CSP backtracking & forward-checking test suite
```

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests

```bash
python -m unittest discover -s tests -v
```

---

## Deploy as a Live Website (GitHub + Streamlit Community Cloud)

1. Push or upload all files in this folder to your GitHub repository:  
   `https://github.com/Abdullahsaadsharief/Smart-College-Timetable-Generator`
2. Go to **[share.streamlit.io](https://share.streamlit.io)** and sign in with GitHub.
3. Click **Create app** → Select repository `Abdullahsaadsharief/Smart-College-Timetable-Generator`, branch `main`, and Main file path `app.py` (or `smart_college_timetable/app.py` if uploaded inside a subfolder).
4. Click **Deploy** to get a public website URL.
