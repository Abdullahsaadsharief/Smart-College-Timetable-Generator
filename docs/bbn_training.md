# Bayesian Belief Network (BBN) Training Guide & Academic Report Material (`bbn_training.md`)

This guide explains **how the Smart College Timetable Generator learns its Bayesian Belief Network parameters from 10,000 training records** in clear, step-by-step language, followed by structured material aligned with all six required academic report sections.

---

## Part A: Beginner-Friendly Walkthrough of BBN Training

### 1. Why Does CSP Not Need Training, While BBN Does?
- **CSP (Constraint Satisfaction Problem with Recursive Backtracking)** enforces **deterministic hard laws** (e.g., a teacher cannot be in two classrooms at the same time; a 60-student section cannot fit in a 40-seat room). Hard laws do not depend on historical preferences — they are logical constraints verified with 100% certainty by `constraints.py`.
- **BBN (Bayesian Belief Network)** models **uncertain soft preferences** (e.g., how comfortable students and faculty feel during a 4th-period afternoon lecture after already attending 3 classes that day).
  - In **Version 1.0**, the 25 rows of Conditional Probability Tables (CPTs) in `bbn.py` were manually written domain assumptions (`heuristic`).
  - In **Version 2.0**, `train_bbn.py` **learns all 25 CPT rows from 10,000 training observations**, saves them to `models/trained_bbn.json`, and evaluates them on **2,500 completely separate held-out testing observations**.

### 2. The 7-Node BBN Structure (Unchanged)
- **4 Evidence Nodes (Observed during scheduling):** `TimeOfDay`, `SessionType`, `GroupLoad`, `FacultyLoad`
- **2 Hidden / Intermediate Nodes:** `StudentComfort` (parents: `TimeOfDay`, `SessionType`, `GroupLoad`) and `FacultyComfort` (parent: `FacultyLoad`)
- **1 Output Node:** `SlotQuality` (parents: `StudentComfort`, `FacultyComfort`)
- **Total Learned CPT Rows:** $18 + 3 + 4 = 25$ conditional distributions (50 individual probabilities).

### 3. Parameter Learning Formulas (`train_bbn.py`)

#### A. Ordinary Frequency-Based Maximum Likelihood Estimation (MLE, $\alpha = 0$)
When all 7 variables are observed in the training set, the unsmoothed MLE probability for node $X$ taking state $x$ given parent configuration $u$ is simply the empirical frequency ratio:

$$P_{\text{MLE}}(X = x \mid \text{Parents}(X) = u) = \frac{\text{Count}(X = x, \text{Parents}(X) = u)}{\text{Count}(\text{Parents}(X) = u)}$$

#### B. Add-Alpha Smoothed Estimator / Laplace Smoothing ($\alpha = 1.0$, Default)
If any rare parent-state combination has zero or very few observations, unsmoothed MLE can produce harsh $0.0$ probabilities or division by zero. **Add-Alpha (Laplace) Smoothing** adds a small pseudo-count $\alpha > 0$ to every possible state $k \in \{1, \dots, K\}$ of node $X$:

$$P_{\alpha}(X = x \mid \text{Parents}(X) = u) = \frac{\text{Count}(X = x, \text{Parents}(X) = u) + \alpha}{\text{Count}(\text{Parents}(X) = u) + \alpha \cdot K}$$

- Here $K = 2$ for every conditional node (`high`/`low` for comfort nodes, `good`/`poor` for `SlotQuality`), and default $\alpha = 1.0$.
- **Important statistical distinction:** Add-alpha smoothing is a **smoothed / regularized (MAP with symmetric Dirichlet prior)** estimator rather than ordinary unsmoothed MLE. Both $\alpha = 0.0$ (pure MLE) and $\alpha > 0$ (Laplace/add-alpha) are supported via `--alpha`.

#### C. Optional Latent-Variable Expectation-Maximization (`--algorithm em`)
If a future real-world dataset contains only the 4 evidence nodes plus observed `SlotQuality` (and **not** `StudentComfort` or `FacultyComfort`), `train_bbn.py` supports **Expectation-Maximization (EM)** (`learn_cpts_em()`):
- **E-step:** Computes the posterior weight $P(sc, fc \mid t, s, g, f, sq; \theta^{(k)})$ for each record using Bayes' rule and accumulates expected sufficient statistics.
- **M-step:** Updates all 25 CPT rows from the expected counts (with optional $\alpha$ smoothing).
- **Safeguards:** Uses reproducible multi-restart initialization, tracks complete log-likelihood history until convergence ($\Delta \ell < 10^{-6}$), selects the highest-likelihood restart, and explicitly records a warning that latent state labels (`high`/`low`) require post-hoc semantic inspection because of latent-variable label-switching identifiability.

---

## Part B: Actual Learned CPTs & Worked Numerical Examples

All numbers below come directly from running `train_bbn.py --alpha 1.0 --seed 42` on the 10,000 training rows (`data/processed/training_data.csv`, SHA-256 `4dd376d4...`).

### Example 1: How One CPT Row Is Learned from Raw Training Counts
Take the parent configuration `StudentComfort | (morning, lecture, light)` in `models/training_metadata.json`:
- Observed training counts: `high = 1,136`, `low = 71`, total $N = 1,207$.
- Applying Laplace smoothing ($\alpha = 1.0, K = 2$):

$$P(\text{StudentComfort}=\text{high} \mid \text{morning, lecture, light}) = \frac{1136 + 1}{1207 + 2(1)} = \frac{1137}{1209} \approx 0.940447$$

$$P(\text{StudentComfort}=\text{low} \mid \text{morning, lecture, light}) = \frac{71 + 1}{1207 + 2(1)} = \frac{72}{1209} \approx 0.059553$$

Check normalization: $0.940447 + 0.059553 = 1.000000$.

Similarly, for `FacultyComfort | light` (`high = 3,934`, `low = 617`, total $N = 4,551$):
$$P(\text{FacultyComfort}=\text{high} \mid \text{light}) = \frac{3934 + 1}{4551 + 2} = \frac{3935}{4553} \approx 0.864265$$

And for `SlotQuality | (high, high)` (`good = 3,858`, `poor = 337`, total $N = 4,195$):
$$P(\text{SlotQuality}=\text{good} \mid \text{high, high}) = \frac{3858 + 1}{4195 + 2} = \frac{3859}{4197} \approx 0.919466$$

### Example 2: Exact Marginalized Inference Using the Trained BBN (`bbn.py`)
At scheduling time, `StudentComfort` and `FacultyComfort` are **unobserved hidden nodes**. We compute $P(\text{SlotQuality}=\text{good} \mid t, s, g, f)$ by summing over all 4 combinations of `(sc, fc)`:

$$P(\text{good} \mid t, s, g, f) = \sum_{sc \in \{\text{high, low}\}} \sum_{fc \in \{\text{high, low}\}} P(\text{good} \mid sc, fc) \cdot P(sc \mid t, s, g) \cdot P(fc \mid f)$$

#### Case 2A — Favorable Slot: `(morning, lecture, light, light)`
| `(StudentComfort, FacultyComfort)` | $P(\text{good} \mid sc, fc)$ | $P(sc \mid t, s, g)$ | $P(fc \mid f)$ | Product Term |
|---|---:|---:|---:|---:|
| `(high, high)` | `0.919466` | `0.940447` | `0.864265` | `0.747338` |
| `(high, low)` | `0.621729` | `0.940447` | `0.135735` | `0.079365` |
| `(low, high)` | `0.519796` | `0.059553` | `0.864265` | `0.026754` |
| `(low, low)` | `0.144988` | `0.059553` | `0.135735` | `0.001172` |
| **Total** $P(\text{SlotQuality}=\text{good} \mid \text{evidence})$ | | | | **`0.854628`** *(vs. `0.882200` heuristic)* |

#### Case 2B — Fatiguing Slot: `(afternoon, lecture, heavy, heavy)`
| `(StudentComfort, FacultyComfort)` | $P(\text{good} \mid sc, fc)$ | $P(sc \mid t, s, g)$ | $P(fc \mid f)$ | Product Term |
|---|---:|---:|---:|---:|
| `(high, high)` | `0.919466` | `0.081395` | `0.264759` | `0.019815` |
| `(high, low)` | `0.621729` | `0.081395` | `0.735241` | `0.037207` |
| `(low, high)` | `0.519796` | `0.918605` | `0.264759` | `0.126419` |
| `(low, low)` | `0.144988` | `0.918605` | `0.735241` | `0.097924` |
| **Total** $P(\text{SlotQuality}=\text{good} \mid \text{evidence})$ | | | | **`0.281365`** *(vs. `0.328240` heuristic)* |

#### Case 2C — Multi-Period Lab Averaging
For a 2-period laboratory occupying Period 2 (`morning`) and Period 3 (`midday`), `score_slot()` evaluates `predict_slot_quality()` separately for each occupied period (using the student group's and faculty member's current daily load before placing the lab) and returns the arithmetic mean of the two period scores.

---

## Part C: Professor's Six Required Academic Report Sections

Below is ready-to-adapt academic material organized into the six sections specified for the course report.

### 1. Abstract
University timetable scheduling requires simultaneously satisfying rigid institutional constraints (zero instructor, room, or student-group overlaps, room capacities, lab equipment, and consecutive laboratory periods) and human-centered soft preferences (avoiding fatiguing late-afternoon lectures and overloaded daily schedules). This project implements a hybrid Artificial Intelligence scheduling system combining a **Constraint Satisfaction Problem (CSP)** solver using Recursive Backtracking, Minimum Remaining Values (MRV/MCV), Least Constraining Value (LCV), and Forward Checking with a **data-trained Bayesian Belief Network (BBN)**. Rather than relying on hand-coded probabilities, all 25 Conditional Probability Table (CPT) rows of the 7-node BBN are learned via Add-Alpha Smoothed Maximum Likelihood Estimation ($\alpha = 1.0$) from **10,000 synthetic training observations** (strictly isolated from 2,500 validation and 2,500 held-out testing observations via scenario-grouped splitting). On held-out synthetic testing data using strictly the 4 observable evidence variables as inputs, the trained BBN achieves **0.6788 accuracy, 0.2085 Brier score, 0.6056 log loss, 0.6578 ROC-AUC, and 0.0088 Expected Calibration Error (ECE)** — reducing calibration error by **3.16×** compared to the original heuristic BBN (`ECE = 0.0278`). When integrated as a soft slot-ranking heuristic inside the CSP solver, the trained BBN preserves 0 hard-constraint violations while eliminating 100% of afternoon Period-4 sessions on the default 12-session dataset and reducing afternoon sessions by 90.5% (21 to 2) on an extended 35-session benchmark.

### 2. Literature Review
1. **Bayesian Networks & Probabilistic Reasoning:** Pearl (1988) formalized Bayesian Belief Networks as Directed Acyclic Graphs (DAGs) encoding conditional independence assumptions and exact inference via marginalization. Koller and Friedman (2009) established modern foundations for parameter learning in graphical models, including Maximum Likelihood Estimation (MLE), Dirichlet/Laplace smoothing for finite-sample regularization, and Expectation-Maximization (EM) for partially observed networks.
2. **Constraint Satisfaction Problems & Backtracking Search:** Russell and Norvig (*Artificial Intelligence: A Modern Approach*, 4th ed., 2020) formalize CSP solving through Recursive Backtracking augmented with Minimum Remaining Values (MRV / Most Constrained Variable) for variable ordering, Least Constraining Value (LCV) for value ordering, and Forward Checking for early domain wipeout detection.
3. **Educational Timetabling Benchmarks:** Schaerf (1999) surveyed university course timetabling formulations distinguishing hard feasibility constraints from soft pedagogical preferences. Müller, Rudová, and Müllerová (2018; International Timetabling Competition 2019, `itc2019.org`) published real-world XML university timetabling instances highlighting scale and administrative penalties, while demonstrating that public optimization benchmarks rarely include human-labeled comfort ratings.
4. **Latent-Variable Parameter Estimation:** Dempster, Laird, and Rubin (1977) introduced the Expectation-Maximization (EM) algorithm for maximum likelihood estimation from incomplete data, which directly applies when intermediate comfort nodes (`StudentComfort`, `FacultyComfort`) are unobserved.

**Verified References:**
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B (Methodological)*, 39(1), 1–22.
- Koller, D., & Friedman, N. (2009). *Probabilistic Graphical Models: Principles and Techniques*. MIT Press.
- Müller, T., Rudová, H., & Müllerová, Z. (2018). University course timetabling and International Timetabling Competition 2019. *Proceedings of PATAT 2018*, 5–31.
- Pearl, J. (1988). *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*. Morgan Kaufmann.
- Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.
- Schaerf, A. (1999). A survey of automated timetabling. *Artificial Intelligence Review*, 13(2), 87–127.

### 3. Description of the Algorithm
The hybrid architecture cleanly separates **feasibility** from **preference**:
1. **Offline BBN Parameter Learning (`train_bbn.py`):** Loads `data/processed/training_data.csv` ($N = 10{,}000$), validates schema/domains/leakage, computes Laplace-smoothed CPTs ($\alpha = 1.0$) for `StudentComfort` (18 rows), `FacultyComfort` (3 rows), and `SlotQuality` (4 rows), verifies normalization, and serializes `models/trained_bbn.json`.
2. **Online CSP + BBN Scheduling (`scheduler.py` + `bbn.py` + `constraints.py`):**
   - `data.py` normalizes subjects into atomic scheduling tasks (e.g., 2-period labs and 1-period lectures).
   - At each recursion step in `_backtrack()`, MCV/MRV selects the unassigned task with the fewest valid `(slot, room)` candidates (tie-breaking by duration and degree).
   - Valid candidates are pre-filtered strictly by `constraints.py` hard rules.
   - If BBN mode is active (`heuristic` or `trained`), `slot_scorer` computes $P(\text{SlotQuality}=\text{good} \mid \text{evidence})$ for every valid candidate using the **current partial timetable's** daily loads (`count_existing_daily_periods`), stably sorting valid candidates highest-score-first while preserving LCV ordering on ties.
   - Forward Checking verifies every remaining unassigned task still retains at least one valid candidate before recursing; otherwise backtracking undoes the assignment.
   - Finally, `constraints.validate_timetable()` performs an independent full-schedule audit before results are accepted or exported.

### 4. Algorithm — Pseudocode & Worked Example
```text
ALGORITHM 1: TrainBBN_Laplace(D_train, alpha = 1.0)
  ASSERT |D_train| >= 10000 AND NoLeakage(D_train, D_val, D_test)
  FOR each node X in [StudentComfort, FacultyComfort, SlotQuality]:
      K <- |States(X)|
      FOR each parent_state u in AllParentCombinations(Parents(X)):
          total <- Count(r in D_train where Parents(X)(r) == u)
          FOR each state x in States(X):
              c <- Count(r in D_train where Parents(X)(r) == u AND X(r) == x)
              CPT[X][u][x] <- (c + alpha) / (total + alpha * K)
  VALIDATE every row sums to 1.0 and lies in [0, 1]
  SAVE CPTs + metadata to models/trained_bbn.json

ALGORITHM 2: SolveTimetable_CSP_BBN(tasks, slots, rooms, bbn_model)
  FUNCTION Backtrack(assignment, remaining_tasks):
      IF remaining_tasks is empty:
          RETURN assignment
      task <- SelectVariable_MRV_MCV(remaining_tasks, assignment)
      candidates <- ValidHardConstraintCandidates(task, assignment)
      candidates <- OrderBy_LCV(candidates)
      IF bbn_model is not None:
          // Stable sort preserves LCV order on ties; never violates hard constraints
          candidates <- StableSortDescending(candidates, key = c -> ScoreSlot_BBN(task, c, assignment, bbn_model))
      FOR each candidate in candidates:
          assignment.add(task -> candidate)
          IF ForwardCheckPasses(remaining_tasks - {task}, assignment):
              result <- Backtrack(assignment, remaining_tasks - {task})
              IF result is not None:
                  RETURN result
          assignment.remove(task)
      RETURN None
```
*(Use Worked Examples 1 and 2A/2B from Part B above directly as the numerical worked example in the report.)*

### 5. Program Code Map
| Module | Core Responsibilities | Key Functions / Classes |
|---|---|---|
| `scripts/generate_training_data.py` | Reproducible 15,000-row synthetic data generator with grouped splits & SHA-256 metadata | `generate_synthetic_dataset()`, `build_grouped_splits()` |
| `train_bbn.py` | Dataset validation, leakage checks, 10,000-row gate, MLE / Laplace / EM parameter learning | `validate_dataset_records()`, `check_split_leakage()`, `learn_cpts_mle_smoothed()`, `learn_cpts_em()`, `train_bbn_pipeline()` |
| `evaluate_bbn.py` | Evidence-only held-out test metrics, calibration, validation threshold tuning, 3-mode scheduling benchmarks | `evaluate_bbn_on_records()`, `compute_binary_classification_metrics()`, `compute_roc_auc()`, `compare_scheduling_modes()` |
| `bbn.py` | 7-node BBN definition, heuristic & trained `BBNModel` loader, exact marginalization, multi-period lab averaging | `load_trained_bbn()`, `infer_slot_quality_distribution()`, `predict_slot_quality()`, `score_slot()`, `make_slot_scorer()` |
| `scheduler.py` | CSP solver with Recursive Backtracking, MCV/MRV, LCV, Forward Checking, optional `slot_scorer` | `generate_timetable()`, `_backtrack()` |
| `constraints.py` | Authoritative hard-constraint checkers & independent full-timetable validator (unchanged) | `is_valid_assignment()`, `validate_timetable()` |
| `timetable_utils.py` | 3-mode pipeline orchestration, config signature staleness detection, grid & CSV builders | `run_scheduling_pipeline()`, `compute_config_signature()`, `build_master_schedule_dataframe()` |
| `app.py` | 8-page Streamlit web app including `BBN Model Training & Evaluation` dashboard & 3-mode comparison | `TimetableSessionStateManager`, `render_bbn_page()`, `render_bbn_training_evaluation_page()`, `render_generate_page()` |

### 6. Results, Analysis of Results & Screenshot Checklist

#### Held-Out Test Evaluation (`n = 2,500`, Evidence-Only Inputs, Threshold = `0.50`, Synthetic Data)
| Model | Accuracy | Precision | Recall | F1-Score | Brier Score ↓ | Log Loss ↓ | ROC-AUC ↑ | Calibration ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority Baseline (`good`) | `0.6600` | `0.6600` | `1.0000` | `0.7952` | `0.2244` | `0.6411` | `0.5000` | `0.0053` |
| Original Heuristic BBN | `0.6760` | `0.6825` | `0.9521` | `0.7950` | `0.2113` | `0.6121` | `0.6470` | `0.0278` |
| **Data-Trained BBN (10k, $\alpha=1.0$)** | **`0.6788`** | **`0.6956`** | `0.9127` | `0.7895` | **`0.2085`** | **`0.6056`** | **`0.6578`** | **`0.0088`** |

- **Key Finding:** The trained BBN outperforms both baselines on **Accuracy, Precision, Brier Score, Log Loss, ROC-AUC**, and achieves **3.16× better probability calibration** (`ECE = 0.0088` vs. `0.0278`) than the heuristic BBN. On the validation split (`n = 2,500`), tuning the F1 classification threshold yields `0.30` (Val F1 `0.8024` → Test F1 `0.7977`). Note that accuracy (~68%) is naturally bounded by the stochastic noise in human-like preference observations — identical slot conditions do not yield 100% unanimous comfort labels.

#### Three-Mode Timetable Scheduling Benchmark (Shared Reference Evaluation)
| Dataset | Mode | Violations | Sessions | Morn / Mid / Aft | Max Grp / Fac Daily | Trained-Ref Avg (Min) | Heuristic-Ref Avg (Min) | Backtracks |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `sample_data.json` (12s) | CSP Only | 0 | 12/12 | 4 / 2 / **6** | 3 / 3 | `0.7611` (`0.5815`) | `0.7940` (`0.6690`) | 0 |
| `sample_data.json` (12s) | CSP + Heuristic BBN | 0 | 12/12 | 9 / 3 / **0** | 3 / 2 | `0.8285` (`0.7605`) | `0.8494` (`0.7674`) | 0 |
| `sample_data.json` (12s) | **CSP + Trained BBN** | **0** | **12/12** | **9 / 3 / 0** | **3 / 2** | **`0.8285` (`0.7605`)** | **`0.8494` (`0.7674`)** | **0** |
| `demanding_sample_data.json` (35s) | CSP Only | 0 | 35/35 | 12 / 2 / **21** | 5 / 4 | `0.6936` (`0.5023`) | `0.7383` (`0.5788`) | 0 |
| `demanding_sample_data.json` (35s) | CSP + Heuristic BBN | 0 | 35/35 | 21 / 12 / **2** | 4 / 3 | `0.7923` (`0.5023`) | `0.8118` (`0.5788`) | 0 |
| `demanding_sample_data.json` (35s) | **CSP + Trained BBN** | **0** | **35/35** | **21 / 12 / 2** | **4 / 3** | **`0.7923` (`0.5023`)** | **`0.8118` (`0.5788`)** | **0** |

- **Honest Analysis:** Both BBN modes dramatically improve schedule quality over CSP-only (eliminating 100% of afternoon sessions on `sample_data.json` and 90.5% on `demanding_sample_data.json`, while reducing peak daily loads). Because the trained CPTs preserve the same monotonic preference ranking (`morning > midday > afternoon`, `light > medium > heavy`) as the original heuristic CPTs, both BBN modes select identical slot assignments on these two datasets; the trained model's distinct strength is **data-driven probability calibration** (3.16× lower ECE) and empirical adaptability if real institutional survey data reveals different preference orderings (e.g., afternoon labs preferred over morning labs).

#### Recommended Screenshots for the Report
1. **Overview Dashboard** showing KPIs and validation banner.
2. **Bayesian Network (BBN)** page showing the SVG DAG diagram and Live Probability Calculator (`0.8546` Trained vs. `0.8822` Heuristic).
3. **BBN Model Training & Evaluation → Dataset Overview** tab showing 15,000 total / 10,000 train / 2,500 val / 2,500 test split and synthetic provenance banner.
4. **BBN Model Training & Evaluation → Model Training & CPTs** tab showing Original vs. Trained CPT deltas and raw training counts.
5. **BBN Model Training & Evaluation → Evaluation Dashboard** tab showing the 3-model metrics comparison, Confusion Matrix, and 10-bin calibration table.
6. **Generate Timetable** page showing **Compare All 3 Modes Side-by-Side** (`CSP Only` vs. `CSP + Heuristic BBN` vs. `CSP + Data-Trained BBN`).
7. **Results & Exports** page showing the color-coded Weekly Timetable Grid with `LAB 1/2`, `LAB 2/2`, and BBN score pills.
