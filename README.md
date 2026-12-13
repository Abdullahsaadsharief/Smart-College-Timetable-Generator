# Smart College Timetable Generator

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-college-timetable-generator.streamlit.app/)

**Live Web App:** https://smart-college-timetable-generator.streamlit.app/  
**GitHub Repository:** https://github.com/Abdullahsaadsharief/Smart-College-Timetable-Generator

An interactive **Python + Streamlit** web application that automates college timetable generation by combining two Artificial Intelligence paradigms:

1. **Constraint Satisfaction Problem (CSP) with Recursive Backtracking, MCV/MRV, LCV Ordering, and Forward Checking** (`scheduler.py`, `constraints.py`) — strictly enforces all **hard scheduling constraints**.
2. **Data-Trained Bayesian Belief Network (BBN)** (`bbn.py`, `train_bbn.py`, `evaluate_bbn.py`) — learns all **25 Conditional Probability Table (CPT) rows** from **10,000 training records** (excluding 2,500 validation and 2,500 held-out testing records) using Add-Alpha Smoothed Maximum Likelihood Estimation ($\alpha = 1.0$) in plain Python, ranking valid candidate slots by soft comfort probability without ever overriding hard constraints.

> **Dataset Provenance & Academic Notice:**
> After auditing public timetabling benchmarks (ITC 2019, ITC 2007, XHSTT, UniTime/Purdue, Kaggle, UCI ML Repository), none contained observed `StudentComfort`, `FacultyComfort`, and `SlotQuality` survey labels. Rather than fabricating labels onto real benchmarks, this repository uses an explicitly labeled **Synthetic Fallback Dataset** (`scripts/generate_training_data.py`, 15,000 total rows: 10,000 train / 2,500 val / 2,500 test). Metrics reported below evaluate performance on simulated scheduling preference data and do **not** prove real-world institutional accuracy; academic acceptance of synthetic training data requires professor confirmation. See [`docs/dataset_description.md`](docs/dataset_description.md) for the complete provenance audit.

---

## Problem Statement

Generating a conflict-free university timetable is a classic NP-complete combinatorial scheduling problem that must balance two distinct objectives:

- **Hard Feasibility Constraints (Non-Negotiable):** Zero faculty, classroom, or student-group double-bookings; strict adherence to faculty availability; room type compatibility (`lecture` vs. `lab`); room seating capacity $\ge$ student group size; required laboratory equipment; consecutive periods on the same day for multi-period labs; and exact weekly session counts.
- **Soft Human Preferences (Probabilistic):** Avoiding fatiguing late-afternoon theory lectures, preventing overloaded daily schedules for both students and instructors, and prioritizing high-comfort morning/midday slots.

### Why CSP Does Not Need Training, While BBN Does
- **CSP (`scheduler.py`, `constraints.py`)** enforces exact deterministic laws — a teacher cannot be in two rooms simultaneously regardless of historical data, so CSP does not require statistical training.
- **BBN (`bbn.py`, `train_bbn.py`)** models uncertain human comfort probabilities. While Version 1.0 relied on manually authored heuristic CPTs, Version 2.0 replaces hand-coded guesses with **data-driven parameter learning** from 10,000 training observations while preserving the original heuristic CPTs for side-by-side baseline comparison across **three explicit scheduling modes**:
  1. **CSP Only** (`csp_only`) — BBN disabled; pure MCV/MRV + LCV + Forward Checking.
  2. **CSP + Original Heuristic BBN** (`heuristic`) — original manually defined CPTs (`1.0.0-heuristic`).
  3. **CSP + Data-Trained BBN** (`trained`) — learned CPTs loaded from `models/trained_bbn.json` (`2.0.0-trained`, default when BBN is enabled).

---

## Bayesian Belief Network Architecture

```mermaid
flowchart LR
    T["TimeOfDay<br/>(morning, midday, afternoon)"] --> SC["StudentComfort<br/>[Hidden: high, low]"]
    S["SessionType<br/>(lecture, lab)"] --> SC
    G["GroupLoad<br/>(light, medium, heavy)"] --> SC
    F["FacultyLoad<br/>(light, medium, heavy)"] --> FC["FacultyComfort<br/>[Hidden: high, low]"]
    SC --> SQ["SlotQuality<br/>[Output: good, poor]"]
    FC --> SQ
```

### Dataset Attributes & Category Conventions (`data/processed/*.csv`)

| Column | Role | States / Values | Mapping in `bbn.py` |
|---|---|---|---|
| `record_id` | Provenance ID | `OBS_000001` – `OBS_015000` | Checked for uniqueness across all splits |
| `scenario_id` | Group Split Key | `SCN_0001` – `SCN_0750` | Enforces **zero cross-split scenario leakage** |
| `TimeOfDay` | Evidence Node | `morning`, `midday`, `afternoon` | Periods 1–2 (`morning`), Period 3 (`midday`), Periods 4+ (`afternoon`) |
| `SessionType` | Evidence Node | `lecture`, `lab` | Matches normalized task `session_type` |
| `GroupLoad` | Evidence Node | `light`, `medium`, `heavy` | Existing daily periods for student group: `0–1` (`light`), `2` (`medium`), `3+` (`heavy`) |
| `FacultyLoad` | Evidence Node | `light`, `medium`, `heavy` | Existing daily periods for faculty member: `0–1` (`light`), `2` (`medium`), `3+` (`heavy`) |
| `StudentComfort` | Hidden Node | `high`, `low` | Parents: `(TimeOfDay, SessionType, GroupLoad)` — **18 CPT rows** |
| `FacultyComfort` | Hidden Node | `high`, `low` | Parent: `(FacultyLoad)` — **3 CPT rows** |
| `SlotQuality` | Output Node | `good`, `poor` | Parents: `(StudentComfort, FacultyComfort)` — **4 CPT rows** |

**Total Learned CPT Rows:** $18 + 3 + 4 = \mathbf{25}$ rows (50 conditional probabilities).

### Reproducible Data Split (`seed = 42`, Grouped by `scenario_id`)

| Partition | File | Scenarios | Records | Evidence Cells Covered | SHA-256 (Prefix) |
|---|---|---:|---:|---:|---|
| **Training** | `data/processed/training_data.csv` | 500 | **10,000** | 54 / 54 | `4dd376d48609...` |
| **Validation** | `data/processed/validation_data.csv` | 125 | **2,500** | 54 / 54 | `e625f5633624...` |
| **Testing** | `data/processed/testing_data.csv` | 125 | **2,500** | 54 / 54 | `b8c01683a5b2...` |
| **Total** | `data/raw/synthetic_scheduling_observations.csv` | 750 | **15,000** | 54 / 54 | `a601830e8842...` |

`train_bbn.py` strictly enforces `training_records >= 10,000` (excluding validation and test rows) and fails if any `record_id` or `scenario_id` leaks across partitions.

---

## Mathematical Formulation & Worked Examples

### 1. Parameter Learning (`train_bbn.py`)

- **Ordinary Frequency-Based MLE ($\alpha = 0$):**
$$P_{\text{MLE}}(X = x \mid \text{Parents}(X) = u) = \frac{\text{Count}(X = x, \text{Parents}(X) = u)}{\text{Count}(\text{Parents}(X) = u)}$$

- **Add-Alpha Smoothed Estimator / Laplace Smoothing ($\alpha = 1.0$, default):**
$$P_{\alpha}(X = x \mid \text{Parents}(X) = u) = \frac{\text{Count}(X = x, \text{Parents}(X) = u) + \alpha}{\text{Count}(\text{Parents}(X) = u) + \alpha \cdot K}$$
where $K = 2$ is the number of target states. Add-alpha smoothing is a regularized/smoothed estimator (MAP with a symmetric Dirichlet prior) rather than ordinary unsmoothed MLE, guaranteeing strictly positive well-normalized distributions even for rare or unseen parent states.

- **Optional Latent-Variable EM (`--algorithm em`):** For future real-world datasets where `StudentComfort` and `FacultyComfort` are unobserved, `learn_cpts_em()` supports multi-restart Expectation-Maximization with log-likelihood convergence monitoring.

**Actual CPT Learning Example (`models/training_metadata.json`):**
For `StudentComfort | (morning, lecture, light)`, the 10,000 training records contain `1,136` `high` and `71` `low` observations ($N = 1,207$):
$$P(\text{StudentComfort}=\text{high} \mid \text{morning, lecture, light}) = \frac{1136 + 1}{1207 + 2} = \frac{1137}{1209} \approx \mathbf{0.940447}$$

### 2. Exact Marginalized Inference (`bbn.py`)

At scheduling and testing time, only the 4 observable evidence variables $(t, s, g, f)$ are given. The hidden nodes `StudentComfort` ($sc$) and `FacultyComfort` ($fc$) are marginalized out exactly:

$$P(\text{SlotQuality}=\text{good} \mid t, s, g, f) = \sum_{sc \in \{\text{high, low}\}} \sum_{fc \in \{\text{high, low}\}} P(\text{good} \mid sc, fc) \cdot P(sc \mid t, s, g) \cdot P(fc \mid f)$$

- **Multi-period labs:** `score_slot()` evaluates each occupied period independently against current daily loads and averages the scores across all occupied periods.

### 3. Actual Worked Numerical Examples (Trained BBN vs. Heuristic BBN)

Using the saved learned CPTs in `models/trained_bbn.json` (`SlotQuality`: `high|high = 0.919466`, `high|low = 0.621729`, `low|high = 0.519796`, `low|low = 0.144988`; `FacultyComfort`: `light = 0.864265`, `heavy = 0.264759`):

- **Light-Load Morning Lecture `(morning, lecture, light, light)`:**
  - `(high, high)`: $0.919466 \times 0.940447 \times 0.864265 = 0.747338$
  - `(high, low)`: $0.621729 \times 0.940447 \times 0.135735 = 0.079365$
  - `(low, high)`: $0.519796 \times 0.059553 \times 0.864265 = 0.026754$
  - `(low, low)`: $0.144988 \times 0.059553 \times 0.135735 = 0.001172$
  - **Trained BBN Score:** **`0.854628`** *(Original Heuristic BBN: `0.882200`)*

- **Heavy-Load Afternoon Lecture `(afternoon, lecture, heavy, heavy)`:**
  - `(high, high)`: $0.919466 \times 0.081395 \times 0.264759 = 0.019815$
  - `(high, low)`: $0.621729 \times 0.081395 \times 0.735241 = 0.037207$
  - `(low, high)`: $0.519796 \times 0.918605 \times 0.264759 = 0.126419$
  - `(low, low)`: $0.144988 \times 0.918605 \times 0.735241 = 0.097924$
  - **Trained BBN Score:** **`0.281365`** *(Original Heuristic BBN: `0.328240`)*

---

## Held-Out Model Evaluation Results (`evaluate_bbn.py`)

Evaluated strictly on **`n = 2,500` held-out synthetic test records** using **only the 4 evidence inputs** (`TimeOfDay`, `SessionType`, `GroupLoad`, `FacultyLoad`; hidden nodes never supplied). Default threshold = `0.50`:

| Model | Accuracy | Precision | Recall | F1-Score | Brier Score ↓ | Log Loss ↓ | ROC-AUC ↑ | Calibration ECE ↓ | Confusion Matrix (TP / FP / TN / FN) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Majority Baseline (`good`) | `0.6600` | `0.6600` | `1.0000` | `0.7952` | `0.2244` | `0.6411` | `0.5000` | `0.0053` | 1650 / 850 / 0 / 0 |
| Original Heuristic BBN (`1.0.0`) | `0.6760` | `0.6825` | `0.9521` | `0.7950` | `0.2113` | `0.6121` | `0.6470` | `0.0278` | 1571 / 731 / 119 / 79 |
| **Data-Trained BBN (`2.0.0`, 10k)** | **`0.6788`** | **`0.6956`** | `0.9127` | `0.7895` | **`0.2085`** | **`0.6056`** | **`0.6578`** | **`0.0088`** | 1506 / 659 / 191 / 144 |

- **Validation-Only Threshold Tuning (`n = 2,500` validation split):** Maximizing F1 on validation selects `threshold = 0.30` (Validation F1 = `0.8024` → Held-out Test F1 = `0.7977`, Test Recall = `0.9964`, Test Accuracy = `0.6664`).
- **Key Takeaway:** The Data-Trained BBN outperforms both baselines on **Accuracy, Precision, Brier Score, Log Loss, and ROC-AUC**, and improves probability calibration (**ECE = `0.0088`** vs. `0.0278` — **3.16× lower error**).

---

## Three-Mode Timetable Comparison Results

To prevent apples-to-oranges comparisons across differently calibrated models, every generated timetable is scored under **both shared reference models** (`Trained-Ref` and `Heuristic-Ref`) plus model-independent observable metrics (`constraints.validate_timetable()` passes with **0 violations** on every run):

### 1. Default CSE Sem 3 Dataset (`data/sample_data.json` — 12 sessions, 3 days)

| Scheduling Mode | Hard Violations | Scheduled | Morn / Mid / Aft | Max Daily Grp / Fac | Trained-Ref Avg (Min) | Heuristic-Ref Avg (Min) | Nodes / Backtracks | Time (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **CSP Only** | 0 | 12 / 12 | 4 / 2 / **6** | 3 / 3 | `0.7611` (`0.5815`) | `0.7940` (`0.6690`) | 12 / 0 | 76.2 |
| **CSP + Heuristic BBN** | 0 | 12 / 12 | 9 / 3 / **0** | 3 / 2 | `0.8285` (`0.7605`) | `0.8494` (`0.7674`) | 12 / 0 | 101.7 |
| **CSP + Data-Trained BBN** | **0** | **12 / 12** | **9 / 3 / 0** | **3 / 2** | **`0.8285` (`0.7605`)** | **`0.8494` (`0.7674`)** | **12 / 0** | **80.9** |

### 2. Extended CSE Sem 5 Benchmark (`data/demanding_sample_data.json` — 35 sessions, 4 days, 3 sections)

| Scheduling Mode | Hard Violations | Scheduled | Morn / Mid / Aft | Max Daily Grp / Fac | Trained-Ref Avg (Min) | Heuristic-Ref Avg (Min) | Nodes / Backtracks | Time (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **CSP Only** | 0 | 35 / 35 | 12 / 2 / **21** | 5 / 4 | `0.6936` (`0.5023`) | `0.7383` (`0.5788`) | 35 / 0 | 799.6 |
| **CSP + Heuristic BBN** | 0 | 35 / 35 | 21 / 12 / **2** | 4 / 3 | `0.7923` (`0.5023`) | `0.8118` (`0.5788`) | 35 / 0 | 868.0 |
| **CSP + Data-Trained BBN** | **0** | **35 / 35** | **21 / 12 / 2** | **4 / 3** | **`0.7923` (`0.5023`)** | **`0.8118` (`0.5788`)** | **35 / 0** | **810.1** |

- **Honest Interpretation:** BBN slot ranking eliminates **100%** of afternoon sessions on `sample_data.json` and **90.5%** (`21 → 2`) on the demanding 35-session benchmark while reducing peak student/faculty daily workloads. Because the trained CPTs preserve the same monotonic preference ordering as the heuristic CPTs (`morning > midday > afternoon`, `light > medium > heavy`), both BBN modes choose identical placements on these two instances; the trained model's distinct advantage is **3.16× better probability calibration** and full **data-driven adaptability** when retrained on empirical institutional preferences.

---

## Web Application Features (`app.py`)

- **8 Interactive Workspace Sections:** Overview Dashboard, Slots & Groups, Subjects & Faculty, Rooms & Labs, **Bayesian Network (BBN)**, **BBN Model Training & Evaluation**, **Generate Timetable**, and **Results & Exports**.
- **Sidebar 3-Mode Controls:** Toggle **"Use BBN slot ranking"** and switch **BBN Model Source** (`Data-Trained BBN (10k rows)` vs. `Original Heuristic BBN`) — any change automatically triggers **Outdated Schedule** detection via `compute_config_signature()`. Also includes one-click **Load Extended Benchmark (35s)** and custom JSON upload.
- **BBN Model Training & Evaluation Dashboard:**
  - *Dataset Overview:* Provenance notice, record/split KPIs, category definitions, feature distribution charts, 20-row sample preview, and CSV download buttons.
  - *Model Training & CPTs:* Training metadata, status verification, and side-by-side **Original Heuristic vs. Data-Trained CPT Comparison** with probability deltas and raw training counts.
  - *Held-Out Evaluation Dashboard:* Synthetic evaluation notice, Accuracy / Precision / Recall / F1 / Brier / Log Loss / ROC-AUC / ECE KPIs, 3-model comparison table, visual 2×2 Confusion Matrix, validation threshold note, 10-bin Calibration Reliability table, and saved 3-mode scheduling benchmarks.
- **Interactive Live BBN Probability Calculator:** Switch live between `Data-Trained BBN` and `Original Heuristic BBN` to inspect all 4 marginalization terms.
- **3-Mode Side-by-Side Comparison & Export:** Compare `CSP Only`, `CSP + Heuristic BBN`, and `CSP + Data-Trained BBN`, filter color-coded weekly grids by Student Group / Faculty / Room / Master view, and export verified CSVs.

---

## Project Structure

```text
smart_college_timetable/
├── .devcontainer/devcontainer.json       # Codespaces / Python 3.11 container config
├── .streamlit/config.toml                # Light editorial Streamlit theme & headless server
├── k8s/
│   └── app.yaml                          # Kubernetes Deployment & NodePort Service manifests
├── scripts/
│   └── generate_training_data.py         # Reproducible 15,000-row synthetic data generator
├── data/
│   ├── sample_data.json                  # Default 12-session CSE Sem 3 scheduling dataset
│   ├── demanding_sample_data.json        # Extended 35-session CSE Sem 5 benchmark dataset
│   ├── dataset_metadata.json             # Provenance, simulation assumptions, splits & SHA-256
│   ├── raw/
│   │   └── synthetic_scheduling_observations.csv
│   └── processed/
│       ├── training_data.csv             # 10,000 training records (500 scenarios)
│       ├── validation_data.csv           # 2,500 validation records (125 scenarios)
│       └── testing_data.csv              # 2,500 held-out testing records (125 scenarios)
├── models/
│   ├── trained_bbn.json                  # Saved 25 learned CPT rows + metadata
│   ├── training_metadata.json            # Full training diagnostics & raw CPT counts
│   └── evaluation_metrics.json           # Held-out test metrics & 3-mode benchmarks
├── docs/
│   ├── dataset_description.md            # Public dataset audit, schema & provenance
│   ├── bbn_training.md                   # Beginner training guide & 6-section report material
│   └── viva_questions.md                 # 55 project-specific viva questions & answers
├── tests/
│   ├── test_bbn.py                       # Original BBN unit & pipeline tests (6 tests)
│   ├── test_constraints.py               # Hard-constraint validator tests (18 tests)
│   ├── test_frontend_integration.py      # Pipeline & session-state tests (10 tests)
│   ├── test_scheduler.py                 # CSP backtracking & forward-checking tests (10 tests)
│   ├── test_bbn_training.py              # Dataset validation, 10k gate, MLE/Laplace/EM tests (7 tests)
│   ├── test_bbn_evaluation.py            # Evidence-only metrics, AUC & artifact tests (4 tests)
│   └── test_trained_bbn_integration.py   # 3-mode integration & 8-page AppTest smoke tests (6 tests)
├── app.py                                # Streamlit web application
├── bbn.py                                # Plain-Python BBN inference & trained model loader
├── constraints.py                        # Authoritative hard-constraint validator (unchanged)
├── data.py                               # JSON loader, schema validation & task normalization
├── scheduler.py                          # CSP recursive backtracking solver with slot_scorer
├── timetable_utils.py                    # 3-mode orchestration, staleness hash & CSV export
├── train_bbn.py                          # Dedicated CLI BBN parameter-learning pipeline
├── evaluate_bbn.py                       # Dedicated CLI held-out & 3-mode evaluation pipeline
├── Dockerfile                            # Production Python 3.11-slim container image
├── Jenkinsfile                           # CI/CD build, pytest, and Minikube deploy pipeline
├── .dockerignore                         # Docker build context exclusions
├── requirements.txt                      # Minimal dependencies (streamlit, pandas)
├── LICENSE                               # MIT License
└── README.md                             # Project documentation
```

---

## Installation & CLI Commands

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Only `streamlit>=1.32.0` and `pandas>=2.0.0` are required; all BBN training, EM, evaluation metrics, and CSP search use the Python standard library.)*

### 2. Generate the 15,000-Record Dataset (10,000 Train / 2,500 Val / 2,500 Test)
```bash
python scripts/generate_training_data.py --total-records 15000 --train-count 10000 --val-count 2500 --test-count 2500 --seed 42
```

### 3. Train the Bayesian Belief Network (Enforces >= 10,000 Training Rows)
```bash
python train_bbn.py --dataset-dir data/processed --source-type synthetic --alpha 1.0 --seed 42 --min-train-size 10000 --output-dir models
```
*(For unsmoothed MLE pass `--alpha 0.0`; for datasets without observed comfort columns pass `--algorithm em`.)*

### 4. Evaluate on Held-Out Test Set & Run 3-Mode Scheduling Benchmarks
```bash
python evaluate_bbn.py --model-path models/trained_bbn.json --dataset-dir data/processed --output models/evaluation_metrics.json
```

### 5. Run All Automated Tests (61 Passing Tests)
```bash
python -m unittest discover -s tests -v
```

### 6. Launch the Streamlit Web Application
```bash
streamlit run app.py
```
*(The trained model artifact `models/trained_bbn.json` is pre-committed, so the app loads the trained BBN immediately without retraining on startup.)*

### 7. Deployment Options (Streamlit Cloud, Docker & Kubernetes)

- **Streamlit Community Cloud:** Connected directly to `main` with main file path `app.py` at https://smart-college-timetable-generator.streamlit.app/ (auto-redeploys on push).
- **Docker:**
  ```bash
  docker build -t timetable:latest .
  docker run --rm -p 8501:8501 timetable:latest
  ```
- **CI/CD & Kubernetes:** `Jenkinsfile` builds the Docker image, executes the full automated test suite (`python -m pytest -q -p no:cacheprovider`), loads the image into Minikube, and applies `k8s/app.yaml`.

---

## Limitations & Future Enhancements

### Current Limitations
- **Synthetic Training Data:** Current CPTs are learned from simulated preference observations rather than verified university surveys; professor confirmation is required for academic acceptance, and real institutional deployment requires real student/faculty survey collection.
- **Greedy Soft Ranking vs. Global Soft Optimization:** BBN ranks candidates at each backtracking step (fast, 0 backtracks here) rather than exhaustively optimizing global average score via Branch-and-Bound.
- **Static Period/Load Bucketing:** Time-of-day uses 3 coarse buckets and does not yet model consecutive back-to-back gap fatigue or building-to-building travel distances.

### Future Enhancements
- Collect anonymized semester feedback surveys from students and faculty to retrain `train_bbn.py` on real institutional records (using MLE if comfort items are surveyed, or `--algorithm em` if only overall slot ratings are collected).
- Add Branch-and-Bound soft-objective search with a configurable time budget for global quality maximization.
- Support elective clashes, lunch-break hard constraints, and instructor-specific morning/afternoon preference nodes.

---

## Verified References

- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B (Methodological)*, 39(1), 1–22.
- Koller, D., & Friedman, N. (2009). *Probabilistic Graphical Models: Principles and Techniques*. MIT Press.
- Müller, T., Rudová, H., & Müllerová, Z. (2018). University course timetabling and International Timetabling Competition 2019. *Proceedings of PATAT 2018*, 5–31.
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*. Morgan Kaufmann.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
- Schaerf, A. (1999). A survey of automated timetabling. *Artificial Intelligence Review*, 13(2), 87–127.
