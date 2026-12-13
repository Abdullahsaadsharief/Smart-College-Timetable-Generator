# Dataset Investigation, Schema & Provenance (`dataset_description.md`)

> **Transparency Notice (Synthetic Fallback Data):**
> The default 15,000-record dataset packaged in `data/processed/` is **programmatically generated synthetic data** (`dataset_classification = "synthetic"`, `is_real_world_data = false`). It is **not** real-world institutional survey data, and performance metrics computed on it do **not** prove real-world student or faculty scheduling effectiveness. Academic acceptance of synthetic training records must be confirmed by the project team and course professor.

---

## 1. Public Real-World Dataset Investigation (Phase 3)

Before building a synthetic generator, we systematically investigated major publicly available academic timetabling and machine learning repositories to check whether a legitimate real-world labeled dataset could directly train our 7-node Bayesian Belief Network (`TimeOfDay`, `SessionType`, `GroupLoad`, `FacultyLoad`, `StudentComfort`, `FacultyComfort`, `SlotQuality`).

| Source & Dataset Name | Original Source URL | License / Access | Size / Scope | Available Attributes | Observations vs. Benchmark Instances | Comfort / Quality Labels Present? | Suitability for Our BBN |
|---|---|---|---|---|---|---|---|
| **ITC 2019 — International Timetabling Competition 2019** | https://www.itc2019.org/ | Academic benchmark archive (CC BY 4.0 derivatives; XML problem sets) | 30 university problem instances across 10 institutions (3 datasets: early, middle, late) | Courses, classes, rooms, travel times, student enrollments, time/room penalty weights, distribution constraints | Combinatorial optimization problem instances (XML), **not** human preference observations | **No** — contains administrative penalty weights, not observed `StudentComfort`, `FacultyComfort`, or `SlotQuality` ratings | **Not directly usable** without inventing missing comfort/quality labels |
| **ITC 2007 — Curriculum-Based Course Timetabling (CB-CTT)** | https://satt.diegm.uniud.it/ctt/ | Academic benchmark archive (University of Udine) | 21 `.ctt` instances (`comp01`–`comp21`) | Curricula, courses, teachers, rooms, days, periods per day, unavailability constraints, compactness/room-stability penalty rules | Combinatorial optimization instances, **not** empirical observations | **No** — no student/faculty comfort observations | **Not directly usable** |
| **XHSTT — High School Timetabling Archive (ITC 2011)** | https://www.utwente.nl/en/eemcs/dmmp/hstt/ | CC BY / CC BY-NC (varies by contributing country/school XML) | ~40 international high-school XML instances | Events, resources (teachers, classes, rooms), time groups, hard/soft XML constraints (idle times, split events, spread) | Constraint-programming benchmark instances | **No** — no observed comfort or slot quality ratings | **Not directly usable** |
| **UniTime / Purdue University Course Timetabling Benchmarks** | https://www.unitime.org/ | Open-source academic benchmarks (FERPA-anonymized) | Large-scale departmental XML instances (thousands of classes) | Rooms, instructor time preferences (strongly preferred/prohibited codes), student course requests, building coordinates | Operational scheduling inputs & solver benchmarks | **Partial / Misaligned** — contains instructor hard/soft preference codes, but lacks paired student-load + faculty-load + empirical `StudentComfort`/`SlotQuality` outcomes | **Requires redesign or label fabrication** (rejected to preserve scientific integrity) |
| **Kaggle Public Academic Timetabling Datasets** (e.g., LSBU Timetable / Simulated Exam Scheduling CSVs) | https://www.kaggle.com/datasets | Mixed (CC0 / CC BY / custom Kaggle terms) | Small to moderate CSV exports (hundreds to a few thousand rows) | Module codes, room IDs, start/end times, day of week, lecturer IDs, occasionally synthetic difficulty/conflict flags | Raw schedule exports or small student-created synthetic tables | **No** — no verified multi-stakeholder comfort & slot-quality survey labels | **Not suitable** |
| **UCI Machine Learning Repository** | https://archive.ics.uci.edu/ | CC BY 4.0 (per dataset) | 600+ tabular ML datasets (including Student Performance, Higher Education Predictors) | Grades, demographics, attendance, dropout status | Real-world educational tabular datasets | **No** — no period-level timetable slot comfort or faculty daily workload records | **Not suitable** |

### Why We Did Not Manufacture Labels on ITC 2019 / ITC 2007
A common academic pitfall is taking an unlabeled scheduling benchmark like ITC 2019, writing heuristic `if/else` rules to synthesize `StudentComfort` and `SlotQuality` columns, and calling the result "real-world training data." That would misrepresent fabricated labels as empirical observations. Instead, we:
1. Documented the exact attribute gap transparently above.
2. Implemented a reproducible, clearly labeled **Synthetic Fallback Dataset Pipeline** (`scripts/generate_training_data.py`).
3. Designed `train_bbn.py` to seamlessly accept **any future real-world CSV** (either with all 7 observed columns via Add-Alpha Smoothed MLE, or with only the 4 evidence columns + observed `SlotQuality` via latent-variable **Expectation-Maximization (`--algorithm em`)**).

---

## 2. Dataset Schema & Category Conventions

The processed dataset contains **9 columns**: 2 provenance/grouping identifiers and the **7 exact BBN variables** matching `bbn.py`.

| Column | Role in Pipeline | Valid Values | Alignment with `bbn.py` |
|---|---|---|---|
| `record_id` | Unique observation identifier | `OBS_000001` – `OBS_015000` | Checked for duplicate-ID integrity |
| `scenario_id` | Timetable scenario group key | `SCN_0001` – `SCN_0750` | Used for **grouped train/val/test splitting** (zero leakage) |
| `TimeOfDay` | BBN Evidence Node | `morning`, `midday`, `afternoon` | `classify_time_of_day(period)`: periods `1–2` = `morning`, period `3` = `midday`, periods `4+` = `afternoon` |
| `SessionType` | BBN Evidence Node | `lecture`, `lab` | Exact match to normalized task `session_type` (`"lecture"` / `"lab"`) |
| `GroupLoad` | BBN Evidence Node | `light`, `medium`, `heavy` | `classify_load(count)`: `0–1` existing daily periods = `light`, `2` = `medium`, `3+` = `heavy` |
| `FacultyLoad` | BBN Evidence Node | `light`, `medium`, `heavy` | `classify_load(count)`: `0–1` existing daily periods = `light`, `2` = `medium`, `3+` = `heavy` |
| `StudentComfort` | BBN Hidden / Intermediate Node | `high`, `low` | Observed during supervised parameter learning; **marginalized out** at inference/testing time |
| `FacultyComfort` | BBN Hidden / Intermediate Node | `high`, `low` | Observed during supervised parameter learning; **marginalized out** at inference/testing time |
| `SlotQuality` | BBN Output / Target Node | `good`, `poor` | Predicted strictly from the 4 evidence variables during evaluation and scheduling |

> **Note on Repeated Categorical Rows:** Because there are only $3 \times 2 \times 3 \times 3 = 54$ unique evidence combinations and $54 \times 2 \times 2 \times 2 = 432$ total 7-variable states, multiple independent scheduling observations naturally share identical categorical values. Therefore, duplicate detection checks `record_id` uniqueness rather than erroneously dropping repeated categorical combinations.

---

## 3. Synthetic Generation Methodology (`scripts/generate_training_data.py`)

The generator supports two explicitly distinguished modes:

### Mode A: `independent_simulation` *(Default — Used for the Trained Model)*
To avoid trivially memorizing the original hand-crafted CPTs in `bbn.py`, the default generator uses an **independent stochastic latent-utility logistic model with Gaussian perturbation** (seed `42`):

1. **Scenario Grouping:** 750 independent scheduling scenarios (`SCN_0001`–`SCN_0750`), each producing 20 observations (`15,000` total).
2. **Evidence Sampling + Coverage Guarantee:**
   - First, at least `10` observations are guaranteed for every one of the `54` evidence combinations so no parent state is completely empty.
   - Remaining evidence tuples are sampled from realistic college scheduling priors:
     - `TimeOfDay`: `morning` (0.40), `midday` (0.25), `afternoon` (0.35)
     - `SessionType`: `lecture` (0.70), `lab` (0.30)
     - `GroupLoad`: `light` (0.44), `medium` (0.32), `heavy` (0.24)
     - `FacultyLoad`: `light` (0.46), `medium` (0.32), `heavy` (0.22)
3. **Stochastic Outcome Generation (Latent-Utility + Logistic + Gaussian Noise):**
   - For each observation, latent linear utilities combine main effects, time×session interaction effects (e.g., practical labs remain significantly more engaging in midday/afternoon than theory lectures), and zero-mean Gaussian noise $\varepsilon \sim \mathcal{N}(0, \sigma^2)$:
     - $u_{\text{SC}} = 0.25 + \beta_{\text{time}} + \beta_{\text{session}} + \beta_{\text{gload}} + \beta_{\text{time}\times\text{session}} + \varepsilon_{\text{SC}}, \quad \sigma_{\text{SC}} = 0.30$
     - $P(\text{StudentComfort}=\text{high}) = \sigma(u_{\text{SC}}) = \frac{1}{1 + e^{-u_{\text{SC}}}}$; sampled via Bernoulli draw
     - $u_{\text{FC}} = 0.15 + \gamma_{\text{fload}} + \varepsilon_{\text{FC}}, \quad \sigma_{\text{FC}} = 0.25$
     - $P(\text{FacultyComfort}=\text{high}) = \sigma(u_{\text{FC}})$; sampled via Bernoulli draw
     - $u_{\text{SQ}} = \delta_{(\text{SC}, \text{FC})} + \varepsilon_{\text{SQ}}, \quad \sigma_{\text{SQ}} = 0.20$ with pair logits: `(high, high)=2.45`, `(high, low)=0.55`, `(low, high)=0.05`, `(low, low)=-1.95`
     - $P(\text{SlotQuality}=\text{good}) = \sigma(u_{\text{SQ}})$; sampled via Bernoulli draw
   - Because outcomes are sampled stochastically with noise, identical inputs do **not** deterministically map to the same label, and the resulting probabilities differ meaningfully from the original heuristic CPTs in `bbn.py`.

### Mode B: `cpt_recovery` *(Optional Diagnostic Mode)*
Available via `--mode cpt_recovery`. Samples outcomes directly from the original heuristic CPTs in `bbn.py` solely as a **synthetic parameter recovery** sanity check — never presented as independent validation of the heuristic assumptions.

---

## 4. Partitioning, Leakage Prevention & Validation Summary

All 750 scenarios are deterministically shuffled (`random_seed = 42`) and partitioned **by entire `scenario_id` group**:

| Partition | File Path | Scenarios | Valid Records | Evidence Cell Coverage | SHA-256 Checksum |
|---|---|---:|---:|---:|---|
| **Raw Combined** | `data/raw/synthetic_scheduling_observations.csv` | 750 | 15,000 | 54 / 54 | `a601830e8842c5cd18582170ac9c946ee70ddc1d3a3522806fd1c0a18269c423` |
| **Training** | `data/processed/training_data.csv` | 500 | **10,000** | **54 / 54** | `4dd376d48609123576127e1eff986269dd0a29d1524f847d268e70509a04d3a0` |
| **Validation** | `data/processed/validation_data.csv` | 125 | **2,500** | 54 / 54 | `e625f56336248c7f1c710e0f1b6e6c3ebf01c983d986533d58b93be991ea8266` |
| **Testing** | `data/processed/testing_data.csv` | 125 | **2,500** | 54 / 54 | `b8c01683a5b22a23c43a487e210c6a2ab42d3902f2292d83727e78bf1fcd38dd` |

### Verified Class & Feature Distributions (`data/dataset_metadata.json`)

| Attribute | Category | Training (`n=10,000`) | Validation (`n=2,500`) | Testing (`n=2,500`) |
|---|---|---:|---:|---:|
| `TimeOfDay` | `morning` / `midday` / `afternoon` | 3,940 / 2,564 / 3,496 | 1,054 / 607 / 839 | 944 / 664 / 892 |
| `SessionType` | `lecture` / `lab` | 6,933 / 3,067 | 1,720 / 780 | 1,702 / 798 |
| `GroupLoad` | `light` / `medium` / `heavy` | 4,392 / 3,162 / 2,446 | 1,104 / 794 / 602 | 1,095 / 815 / 590 |
| `FacultyLoad` | `light` / `medium` / `heavy` | 4,551 / 3,249 / 2,200 | 1,167 / 777 / 556 | 1,171 / 792 / 537 |
| `StudentComfort` | `high` / `low` | 6,448 (64.5%) / 3,552 (35.5%) | 1,643 / 857 | 1,594 / 906 |
| `FacultyComfort` | `high` / `low` | 6,542 (65.4%) / 3,458 (34.6%) | 1,642 / 858 | 1,618 / 882 |
| `SlotQuality` | `good` / `poor` | **6,653 (66.5%)** / **3,347 (33.5%)** | **1,668 (66.7%)** / **832 (33.3%)** | **1,650 (66.0%)** / **850 (34.0%)** |

### Automated Validation Checks Enforced by `train_bbn.py`
Every training run executes `validate_dataset_records()` and `check_split_leakage()`:
1. **Required columns & data types** (rejects missing columns or non-string/unparseable entries).
2. **Missing values** (rejects blank/null cells in any required BBN column).
3. **Invalid categories** (rejects values outside each node's allowed state domain).
4. **Duplicate source IDs** (rejects duplicate `record_id` values within or across splits).
5. **Class imbalance audit** (computes and warns if any target class falls below 15% or exceeds 85%).
6. **Parent-state combination coverage** (reports any missing rows among the 18 `StudentComfort`, 3 `FacultyComfort`, and 4 `SlotQuality` parent states; handled safely via Add-Alpha smoothing).
7. **Train/Validation/Test leakage check** (enforces zero shared `record_id` and zero shared `scenario_id` across partitions).
8. **Hard 10,000 training record gate** (`training_records >= 10,000`, strictly excluding validation and testing rows; refuses to mark a model as `TRAINED` otherwise).

---

## 5. Adapting to Real-World Institutional Data in the Future

If a university collects 10,000+ anonymized student and faculty slot-feedback records:
- **Complete 7-column survey CSV:** Run `python train_bbn.py --dataset-dir <dir> --source-type real --dataset-name "<Institution Survey>" --alpha 1.0`.
- **5-column operational CSV (4 evidence variables + `SlotQuality`, without `StudentComfort`/`FacultyComfort`):** Run `python train_bbn.py --dataset-dir <dir> --source-type real --algorithm em --em-restarts 5`, which learns CPTs via Expectation-Maximization without fabricating hidden comfort columns.
