# Project Viva Questions & Answers (`viva_questions.md`)

**Project:** Smart College Timetable Generator — Constraint Satisfaction Problem (Recursive Backtracking) + Data-Trained Bayesian Belief Network (BBN)  
**Total Questions:** 55 (grouped across 9 exam categories, including challenging professor follow-ups, exact file/function references, actual trained numbers, and live demonstration steps).

---

## Quick Algorithm → Source File & Function Reference Map

| Algorithm / Mechanism | Exact File | Exact Function(s) / Class(es) |
|---|---|---|
| Synthetic Dataset Generation & Grouped Splitting | `scripts/generate_training_data.py` | `generate_synthetic_dataset()`, `build_grouped_splits()`, `_sample_independent_outcomes()` |
| Dataset Validation & Leakage Detection | `train_bbn.py` | `validate_dataset_records()`, `check_split_leakage()` |
| Add-Alpha Smoothed MLE (Laplace) Parameter Learning | `train_bbn.py` | `learn_cpts_mle_smoothed()`, `train_bbn_pipeline()` |
| Latent-Variable EM Parameter Learning | `train_bbn.py` | `learn_cpts_em()` |
| Exact BBN Marginalized Inference & Multi-Period Lab Averaging | `bbn.py` | `infer_slot_quality_distribution()`, `predict_slot_quality()`, `score_slot()`, `make_slot_scorer()` |
| Feature Bucketing & Partial-Schedule Load Counting | `bbn.py` | `classify_time_of_day()`, `classify_load()`, `count_existing_daily_periods()` |
| Safe Trained Model Loading & Validation | `bbn.py` | `BBNModel`, `load_trained_bbn()`, `validate_cpt_bundle()`, `get_trained_bbn_status()` |
| Held-Out Model Evaluation & 3-Mode Benchmarks | `evaluate_bbn.py` | `evaluate_bbn_on_records()`, `compute_binary_classification_metrics()`, `compute_roc_auc()`, `compute_calibration_bins()`, `tune_threshold_on_validation()`, `compare_scheduling_modes()` |
| CSP Recursive Backtracking, MCV/MRV, LCV & Forward Checking | `scheduler.py` | `generate_timetable()`, `_backtrack()`, `_select_next_task()`, `_order_candidates()`, `_forward_check()` |
| Authoritative Hard-Constraint Verification | `constraints.py` | `is_valid_assignment()`, `validate_timetable()`, `check_faculty_availability()`, `check_consecutive_lab_periods()` |
| 3-Mode Pipeline Orchestration & Staleness Detection | `timetable_utils.py` | `run_scheduling_pipeline()`, `compute_config_signature()`, `build_master_schedule_dataframe()`, `export_timetable_to_csv()` |
| Streamlit Web Application & Training Dashboard | `app.py` | `TimetableSessionStateManager`, `render_bbn_page()`, `render_bbn_training_evaluation_page()`, `render_generate_page()` |

---

## Section 1: Problem Formulation, Architecture & Algorithm Choice (Q1–Q6)

### Q1. Why did you choose both CSP and BBN for college timetable generation?
**Answer:** College timetabling has two fundamentally different kinds of rules:
1. **Hard constraints** (e.g., no double-booked teacher/room/class, capacity limits, equipment match, consecutive lab periods) are deterministic and must never be violated — **CSP with Recursive Backtracking** guarantees 100% hard-constraint compliance (`scheduler.py`, `constraints.py`).
2. **Soft preferences** (e.g., students focus better in morning lectures than heavy-load afternoon lectures; faculty fatigue rises after 2–3 daily periods) are uncertain and probabilistic — a **Bayesian Belief Network (BBN)** models these dependencies cleanly and ranks valid candidate slots (`bbn.py`).

### Q2. Why does the CSP algorithm NOT require training data?
**Answer:** CSP is a **symbolic, rule-based search algorithm**, not a statistical learner. Hard scheduling laws (like "Professor A cannot teach in Room 101 and Lab 202 during `MON_1`") are exact logical axioms defined directly in `constraints.py`. Training data cannot relax or learn logical impossibilities — a clash is always invalid regardless of past timetables.

### Q3. Why was the original BBN not trained, and what changed in this upgrade?
**Answer:** In Version 1.0, all 25 rows of the three CPTs (`STUDENT_COMFORT_CPT`, `FACULTY_COMFORT_CPT`, `SLOT_QUALITY_CPT` in `bbn.py`) were manually written heuristic estimates based on domain intuition. In Version 2.0, we built `train_bbn.py` to learn all 25 CPT rows directly from **10,000 training records** using Add-Alpha Smoothed MLE ($\alpha = 1.0$), saved them to `models/trained_bbn.json`, evaluated them strictly on **2,500 held-out test records** via `evaluate_bbn.py`, and integrated three explicit scheduling modes (`csp_only`, `heuristic`, `trained`) while preserving the original heuristic CPTs as a reproducible baseline.

### Q4. What is the difference between hard constraints and soft constraints in your system?
**Answer:**
- **Hard constraints** (`constraints.py`): Mandatory feasibility rules — faculty availability, zero faculty/room/student-group clashes, room type match (lecture vs. lab), room capacity ≥ group size, required equipment, consecutive periods for multi-period labs, and exact weekly session counts. Violating even one invalidates the timetable.
- **Soft constraints** (`bbn.py`): Desirable quality preferences — preferring morning/midday over late afternoon and avoiding heavy daily loads for students and faculty. The BBN ranks valid slots but can **never** violate a hard constraint.

### Q5. Why did you not replace the BBN with a Neural Network or Random Forest?
**Answer:** A 7-node BBN offers three crucial advantages for academic timetabling:
1. **Transparency & interpretability:** Every one of the 25 learned CPT rows can be inspected directly by faculty and administrators in the web UI.
2. **Causal / structural modularity:** Separating `StudentComfort` and `FacultyComfort` as intermediate nodes lets us perform exact marginalization over hidden factors using only 4 observable scheduling features.
3. **Lightweight plain-Python execution:** Inference requires only 4 floating-point products and a sum per candidate slot, adding minimal overhead inside the CSP backtracking loop with zero heavy ML library dependencies.

### Q6. How do the CSP and BBN communicate during timetable generation?
**Answer:** Inside `timetable_utils.py:run_scheduling_pipeline()`, when BBN mode is active (`heuristic` or `trained`), `bbn.make_slot_scorer(model)` creates a callable `slot_scorer(task, candidate, partial_timetable, context)` and passes it to `scheduler.generate_timetable(..., slot_scorer=...)`. Inside `scheduler.py:_backtrack()`, the solver first filters candidates strictly through hard constraints and LCV ordering, then stably sorts those valid candidates in descending order of their BBN probability score. Ties preserve the original LCV order.

---

## Section 2: Dataset Provenance, Real vs. Synthetic Data & Splits (Q7–Q15)

### Q7. What dataset did you use to train the BBN, and where did it originate?
**Answer:** We first audited major public timetabling and ML repositories — **ITC 2019** (`itc2019.org`), **ITC 2007 CB-CTT**, **XHSTT (ITC 2011)**, **UniTime/Purdue benchmarks**, **Kaggle**, and the **UCI ML Repository**. None of them contain observed `StudentComfort`, `FacultyComfort`, and `SlotQuality` survey labels (they are combinatorial optimization instances with administrative constraint weights). Rather than fabricating labels onto ITC 2019 and calling it "real data," we transparently built a reproducible **Synthetic Fallback Dataset** generated by `scripts/generate_training_data.py` (`data/processed/training_data.csv`, `validation_data.csv`, `testing_data.csv`, documented in `data/dataset_metadata.json`).

### Q8. Is your dataset real-world data or synthetic data?
**Answer:** It is explicitly labeled **synthetic data** (`dataset_classification = "synthetic"`, `is_real_world_data = false`). Every metadata JSON file, CLI output, README section, and Streamlit dashboard banner clearly states that the observations are simulated via an independent stochastic latent-utility model and do **not** represent real-world institutional survey measurements. Academic acceptance of synthetic data must be confirmed by the professor.

### Q9. How was the synthetic dataset generated? Did you just sample from your old heuristic CPTs?
**Answer:** **No.** By default (`--mode independent_simulation`), `scripts/generate_training_data.py` uses an **independent latent-utility logistic model with Gaussian noise** ($\sigma_{\text{SC}}=0.30, \sigma_{\text{FC}}=0.25, \sigma_{\text{SQ}}=0.20$) and explicit time × session interaction terms, distinct from `bbn.py`'s original heuristic CPTs. That is why the learned probabilities genuinely differ from the heuristic values (e.g., `morning, lecture, light, light` shifts from `0.8822` heuristic to `0.8546` trained, and `afternoon, lecture, heavy` student comfort drops from `0.18` heuristic to `0.0814` trained). We also include a separate `--mode cpt_recovery` strictly as a synthetic parameter-recovery diagnostic.

### Q10. Why did you generate 15,000 total records with 10,000 strictly in the training split?
**Answer:** Our requirement specifies **at least 10,000 training records excluding validation and testing records**. By generating 15,000 total observations across 750 independent scheduling scenarios (20 observations per scenario) and splitting them **10,000 training / 2,500 validation / 2,500 testing**, we satisfy the 10,000-record training minimum cleanly without ever counting validation or test records toward training. Statistically, 10,000 rows also ensure solid sample coverage across all 54 evidence cells (and all 25 CPT parent rows), reducing sampling variance in conditional frequency estimates.

### Q11. What is the exact difference between Training, Validation, and Testing sets?
**Answer:**
- **Training set (`10,000` rows, `500` scenarios):** Exclusively used by `train_bbn.py` to count state frequencies and learn the 25 CPT rows.
- **Validation set (`2,500` rows, `125` scenarios):** Used strictly for hyperparameter/threshold selection (e.g., finding the optimal F1 threshold `0.30` in `evaluate_bbn.py:tune_threshold_on_validation()`) without touching the test set.
- **Testing set (`2,500` rows, `125` scenarios):** Completely held-out unseen observations used **once** for unbiased final evaluation of Accuracy, Precision, Recall, F1, Brier score, Log Loss, ROC-AUC, and Calibration ECE.

### Q12. What are all the attributes (columns) in the dataset?
**Answer:** There are 9 columns:
- 2 tracking/grouping keys: `record_id` (`OBS_000001`–`OBS_015000`) and `scenario_id` (`SCN_0001`–`SCN_0750`).
- 4 evidence variables: `TimeOfDay` (`morning`, `midday`, `afternoon`), `SessionType` (`lecture`, `lab`), `GroupLoad` (`light`, `medium`, `heavy`), `FacultyLoad` (`light`, `medium`, `heavy`).
- 2 hidden/intermediate variables: `StudentComfort` (`high`, `low`), `FacultyComfort` (`high`, `low`).
- 1 target variable: `SlotQuality` (`good`, `poor`).

### Q13. How does feature preprocessing map live timetable states to BBN evidence buckets?
**Answer:** In `bbn.py`:
- `classify_time_of_day(period)`: Periods `1–2` → `morning`, Period `3` → `midday`, Period `4+` → `afternoon`.
- `classify_load(existing_periods)`: `0–1` existing periods that day → `light`, `2` → `medium`, `3+` → `heavy`.
- `count_existing_daily_periods(partial_timetable, day, group_id, faculty_id, slot_lookup)` counts how many periods the student group and faculty member already have assigned on that candidate day in the current partial timetable (handling multi-period labs across every occupied period).

### Q14. What is data leakage, and how does your pipeline prevent it?
**Answer:** Data leakage occurs when information from validation or test records influences model parameters or preprocessing, causing artificially inflated test metrics. We prevent leakage in three ways:
1. **Grouped splitting by `scenario_id`** (`build_grouped_splits()`): All 20 observations from a given scheduling scenario stay strictly inside one split (500 train / 125 val / 125 test scenarios).
2. **Automated leakage assertion** (`train_bbn.py:check_split_leakage()`): Raises `ValueError` if any `record_id` or `scenario_id` overlaps across splits.
3. **Strict inference separation** (`evaluate_bbn.py:evaluate_bbn_on_records()`): Test evaluation feeds **only** the 4 evidence columns into `infer_slot_quality_distribution()`, never exposing `StudentComfort`, `FacultyComfort`, or `SlotQuality` as inputs.

### Q15. Why are repeated categorical combinations NOT dropped as duplicates?
**Answer:** With 4 discrete evidence nodes, there are only $3 \times 2 \times 3 \times 3 = 54$ distinct evidence tuples (and 432 total 7-variable combinations). In real or simulated scheduling surveys, hundreds of independent students and instructors legitimately experience the same categorical condition `(morning, lecture, light, light)` and report `good`. Dropping duplicate categorical combinations would destroy empirical frequency counts! Instead, `validate_dataset_records()` validates uniqueness on `record_id`.

---

## Section 3: Probability Theory, BBN Structure & Parameter Learning (Q16–Q26)

### Q16. What is Conditional Probability, and how is it used here?
**Answer:** Conditional probability $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ is the probability of event $A$ occurring given that event $B$ is known. Every row of our BBN's CPTs stores a conditional probability distribution — for example, $P(\text{StudentComfort}=\text{high} \mid \text{morning, lecture, light}) = 0.940447$.

### Q17. State Bayes' Theorem and explain where it applies in your project.
**Answer:** Bayes' Theorem states:
$$P(H \mid E) = \frac{P(E \mid H) \cdot P(H)}{P(E)}$$
In our project:
1. The BBN DAG encodes the factored joint distribution $P(T, S, G, F, SC, FC, SQ) = P(T)P(S)P(G)P(F)P(SC \mid T,S,G)P(FC \mid F)P(SQ \mid SC,FC)$ via the chain rule and conditional independence.
2. Exact inference computes posterior beliefs $P(\text{SlotQuality} \mid T,S,G,F)$ by marginalizing over hidden states.
3. In `train_bbn.py:learn_cpts_em()`, the E-step directly applies Bayes' Theorem to compute posterior responsibilities $P(SC, FC \mid T, S, G, F, SQ)$ given observed evidence and outcome.

### Q18. Describe the exact structure (DAG) of your Bayesian Belief Network.
**Answer:** It is a 3-layer Directed Acyclic Graph with **7 nodes** and **6 directed edges**:
- `TimeOfDay → StudentComfort`
- `SessionType → StudentComfort`
- `GroupLoad → StudentComfort`
- `FacultyLoad → FacultyComfort`
- `StudentComfort → SlotQuality`
- `FacultyComfort → SlotQuality`
Notice the **d-separation / conditional independence** structure: given `FacultyLoad`, `FacultyComfort` is independent of `TimeOfDay`, `SessionType`, and `GroupLoad`; and given `(StudentComfort, FacultyComfort)`, `SlotQuality` is conditionally independent of all four evidence variables. This reduces the total number of parameters from $54$ direct rows to just $18 + 3 + 4 = 25$ compact CPT rows!

### Q19. Why are `StudentComfort` and `FacultyComfort` called hidden (intermediate) nodes?
**Answer:** During live timetable scheduling (and during held-out evaluation), the scheduler only knows the 4 observable slot properties (`TimeOfDay`, `SessionType`, `GroupLoad`, `FacultyLoad`) — it cannot directly measure a student's or professor's mental comfort ahead of time. Therefore `StudentComfort` and `FacultyComfort` act as unobserved latent factors that mediate between observable schedule conditions and final `SlotQuality`, and are summed (marginalized) out during inference.

### Q20. Explain Maximum Likelihood Estimation (MLE) for BBN CPT learning.
**Answer:** When all 7 variables are observed in the training data, the log-likelihood decomposes cleanly across every node and parent configuration. Maximizing log-likelihood gives the closed-form frequency count ratio (`train_bbn.py:learn_cpts_mle_smoothed()` with `alpha=0.0`):
$$P_{\text{MLE}}(X = x \mid \text{Pa}(X) = u) = \frac{\text{Count}(X = x, \text{Pa}(X) = u)}{\text{Count}(\text{Pa}(X) = u)}$$

### Q21. Explain Laplace (Add-Alpha) Smoothing and why it is NOT identical to ordinary MLE.
**Answer:** Laplace smoothing adds $\alpha > 0$ pseudo-counts to each of the $K$ states of node $X$:
$$P_{\alpha}(X = x \mid \text{Pa}(X) = u) = \frac{\text{Count}(X = x, \text{Pa}(X) = u) + \alpha}{\text{Count}(\text{Pa}(X) = u) + \alpha \cdot K}$$
- **Why use it:** It prevents zero-probability estimates and division-by-zero if any parent combination is rare or missing in a dataset (for a missing parent combination with count 0, it safely yields the uniform distribution $1/K = 0.50$).
- **Statistical distinction:** Ordinary MLE maximizes pure data likelihood ($\alpha = 0$), whereas Add-Alpha smoothing is a **regularized / smoothed MAP estimator** corresponding to a symmetric $\text{Dirichlet}(\alpha, \dots, \alpha)$ prior.

### Q22. Walk through an actual CPT calculation using your real training counts.
**Answer:** For `StudentComfort | (morning, lecture, light)` in `models/training_metadata.json`:
- Observed counts in the 10,000 training rows: `high = 1,136`, `low = 71`, total `1,207`.
- With $\alpha = 1.0, K = 2$:
  - $P(\text{high}) = (1136 + 1) / (1207 + 2) = 1137 / 1209 = 0.940447$
  - $P(\text{low}) = (71 + 1) / (1207 + 2) = 72 / 1209 = 0.059553$
- Sum check: $0.940447 + 0.059553 = 1.000000$.

### Q23. Explain exact inference by marginalization in your BBN.
**Answer:** In `bbn.py:infer_slot_quality_distribution()`, we apply the Law of Total Probability to sum out the 4 joint states of the hidden pair `(sc, fc) ∈ {(high, high), (high, low), (low, high), (low, low)}`:
$$P(\text{SlotQuality}=\text{good} \mid t, s, g, f) = \sum_{sc} \sum_{fc} P(\text{good} \mid sc, fc) \cdot P(sc \mid t, s, g) \cdot P(fc \mid f)$$
Because the network is small and exact, no approximate sampling (MCMC) is needed — inference is deterministic and exact to floating-point precision.

### Q24. Walk through an actual worked inference example using your TRAINED BBN probabilities.
**Answer:**
- **Favorable Slot — `(morning, lecture, light, light)`:**
  - `(high, high)`: $0.919466 \times 0.940447 \times 0.864265 = 0.747338$
  - `(high, low)`: $0.621729 \times 0.940447 \times 0.135735 = 0.079365$
  - `(low, high)`: $0.519796 \times 0.059553 \times 0.864265 = 0.026754$
  - `(low, low)`: $0.144988 \times 0.059553 \times 0.135735 = 0.001172$
  - **Sum:** $P(\text{good}) = \mathbf{0.854628}$, $P(\text{poor}) = \mathbf{0.145372}$.
- **Fatiguing Slot — `(afternoon, lecture, heavy, heavy)`:**
  - `(high, high)`: $0.919466 \times 0.081395 \times 0.264759 = 0.019815$
  - `(high, low)`: $0.621729 \times 0.081395 \times 0.735241 = 0.037207$
  - `(low, high)`: $0.519796 \times 0.918605 \times 0.264759 = 0.126419$
  - `(low, low)`: $0.144988 \times 0.918605 \times 0.735241 = 0.097924$
  - **Sum:** $P(\text{good}) = \mathbf{0.281365}$, $P(\text{poor}) = \mathbf{0.718635}$.

### Q25. How are multi-period laboratory sessions scored?
**Answer:** In `bbn.py:score_slot()`, a 2-period lab occupying `[MON_2, MON_3]` evaluates `predict_slot_quality()` separately for Period 2 (`morning`) and Period 3 (`midday`) using the student group's and faculty member's existing daily load prior to placing the lab, then returns the arithmetic average of both period scores.

### Q26. What if a real-world dataset does NOT observe `StudentComfort` and `FacultyComfort`?
**Answer:** `train_bbn.py:learn_cpts_em()` implements **Expectation-Maximization (EM)** for latent variables (`--algorithm em`). It runs multiple seeded random initializations, alternates E-step (computing posterior joint weights over `(sc, fc)` per record via Bayes' rule) and M-step (re-estimating CPTs from expected counts), monitors log-likelihood monotonicity until convergence, and logs an explicit warning that inferred hidden states are mathematically identifiable only up to permutation (label switching) and require semantic verification.

---

## Section 4: Evaluation Metrics, Overfitting & Calibration (Q27–Q35)

### Q27. How did you evaluate the trained BBN without cheating or data leakage?
**Answer:** `evaluate_bbn.py:evaluate_bbn_on_records()` runs strictly on `data/processed/testing_data.csv` ($n = 2{,}500$), which was never read during parameter learning or threshold tuning. Crucially, it passes **only the 4 evidence columns** (`TimeOfDay`, `SessionType`, `GroupLoad`, `FacultyLoad`) to `infer_slot_quality_distribution()` and compares the marginalized probability against the true `SlotQuality` label. A dedicated unit test (`tests/test_bbn_evaluation.py:test_02`) strips `StudentComfort` and `FacultyComfort` completely from the test records to prove inference never reads them.

### Q28. What are your actual held-out test evaluation results, and how do they compare against baselines?
**Answer:** On `n = 2,500` held-out test records at classification threshold `0.50`:
- **Majority Baseline** (always predicts `good`, prior `0.6653`): Accuracy `0.6600`, Precision `0.6600`, Recall `1.0000`, F1 `0.7952`, Brier `0.2244`, Log Loss `0.6411`, ROC-AUC `0.5000`, ECE `0.0053`.
- **Original Heuristic BBN:** Accuracy `0.6760`, Precision `0.6825`, Recall `0.9521`, F1 `0.7950`, Brier `0.2113`, Log Loss `0.6121`, ROC-AUC `0.6470`, ECE `0.0278`.
- **Data-Trained BBN (10k rows, $\alpha = 1.0$):** Accuracy **`0.6788`**, Precision **`0.6956`**, Recall `0.9127`, F1 `0.7895`, Brier **`0.2085`**, Log Loss **`0.6056`**, ROC-AUC **`0.6578`**, ECE **`0.0088`**.
The trained BBN improves Accuracy, Precision, Brier Score, Log Loss, ROC-AUC, and reduces calibration error by **3.16×** over the heuristic BBN.

### Q29. Explain the Confusion Matrix of your Trained BBN.
**Answer:** At threshold `0.50` on the 2,500 test records (`1,650` actual `good`, `850` actual `poor`):
- **True Positives (TP) = `1,506`** (predicted `good`, actually `good`)
- **False Positives (FP) = `659`** (predicted `good`, actually `poor`)
- **True Negatives (TN) = `191`** (predicted `poor`, actually `poor`)
- **False Negatives (FN) = `144`** (predicted `poor`, actually `good`)
From these: $\text{Accuracy} = (1506+191)/2500 = 0.6788$, $\text{Precision} = 1506/(1506+659) = 0.6956$, $\text{Recall} = 1506/(1506+144) = 0.9127$.

### Q30. What is the Brier Score, and why is it especially important for a BBN?
**Answer:** The **Brier Score** is the Mean Squared Error of predicted probabilities:
$$\text{Brier} = \frac{1}{N}\sum_{i=1}^{N} (p_i - y_i)^2$$
Lower is better (`0.0` is perfect). Because our BBN does not make hard binary yes/no cuts inside the scheduler — it **ranks slots using continuous probabilities** — proper scoring rules like **Brier Score (`0.2085`)** and **Log Loss (`0.6056`)** matter much more than binary accuracy at a single cutoff.

### Q31. What is Probability Calibration and Expected Calibration Error (ECE)?
**Answer:** A probabilistic model is well-calibrated if, among all slots where the model predicts $P(\text{good}) \approx 0.75$, approximately $75\%$ truly turn out `good`. **ECE** partitions predictions into 10 equal-width probability bins (`0.0–0.1`, …, `0.9–1.0`) and computes the weighted average absolute difference $|\text{mean\_pred}_b - \text{empirical\_rate}_b|$. Our Trained BBN achieves **`ECE = 0.0088`** (less than 1% average probability error), whereas the uncalibrated Heuristic BBN had `ECE = 0.0278`.

### Q32. What is ROC-AUC, and why is Majority Baseline's ROC-AUC equal to `0.5000`?
**Answer:** **ROC-AUC** (computed exactly via the Mann-Whitney U rank statistic in `evaluate_bbn.py:compute_roc_auc()`) measures the probability that a randomly chosen truly `good` slot receives a higher predicted score than a randomly chosen truly `poor` slot. Because the Majority Baseline assigns the same constant probability (`0.6653`) to every slot, it cannot rank good slots above poor ones, giving `ROC-AUC = 0.5000` (random chance). Our Trained BBN achieves `0.6578` (beating Heuristic `0.6470`).

### Q33. Why did you tune the classification threshold on the Validation set instead of the Test set?
**Answer:** Choosing a threshold directly on the test set leaks test information into model selection and produces optimistically biased metrics. In `evaluate_bbn.py:tune_threshold_on_validation()`, we swept thresholds `0.05`–`0.95` on the 2,500 **validation** rows, selected `threshold = 0.30` (Validation F1 = `0.8024`), and then evaluated `0.30` once on the unseen test set (Test F1 = `0.7977`, Recall = `0.9964`, Accuracy = `0.6664`).

### Q34. How do you check for overfitting in this BBN?
**Answer:** Overfitting occurs when a model memorizes training noise and generalizes poorly to unseen data. Our 7-node BBN has only **25 free scalar parameters** ($18 + 3 + 4$ independent binary probabilities) trained on **10,000 observations** (~400 observations per parameter on average), plus Laplace regularization ($\alpha = 1.0$). We verify absence of overfitting by checking that held-out test calibration is tight (`ECE = 0.0088`) and validation vs. test F1 scores closely match (`0.8024` val vs. `0.7977` test).

### Q35. Why shouldn't you compare two timetables by directly comparing raw probabilities from two differently calibrated BBN models?
**Answer:** Suppose Model A systematically overestimates probabilities by `+0.05` (like our Heuristic BBN predicting `0.8822` vs. Trained `0.8546`). Comparing Model A's schedule scored by Model A against Model B's schedule scored by Model B would be an **apples-to-oranges calibration artifact**. Instead, `evaluate_bbn.py:compare_scheduling_modes()` scores all three schedules (`csp_only`, `heuristic`, `trained`) using **both shared reference models** (`Trained-Ref Avg` and `Heuristic-Ref Avg`) alongside **model-independent observable metrics** (morning/midday/afternoon counts, max daily group/faculty periods).

---

## Section 5: CSP Search, Heuristics & Complexity (Q36–Q42)

### Q36. Explain how Recursive Backtracking works in `scheduler.py`.
**Answer:** `_backtrack()` builds a timetable one task at a time:
1. **Base case:** If all tasks are assigned, return the complete timetable.
2. **Select variable:** Pick the most constrained unassigned task via MRV/MCV.
3. **Iterate ordered values:** Try each valid `(slot, room)` candidate (ordered by LCV, and stably re-ranked by BBN score if enabled).
4. **Forward Check & Recurse:** Assign the candidate; if every remaining unassigned task still has ≥ 1 valid slot, recurse deeper.
5. **Backtrack:** If a branch hits a dead end, undo the assignment and try the next candidate.

### Q37. Explain MCV / MRV, LCV, and Forward Checking in your scheduler.
**Answer:**
- **MCV / MRV (Minimum Remaining Values / Most Constrained Variable)** (`_select_next_task()`): Selects the unassigned task with the fewest valid `(slot, room)` placements first (fail-first principle — e.g., 2-period labs with restricted rooms are scheduled early before slots fill up).
- **LCV (Least Constraining Value)** (`_order_candidates()`): Prefers candidates that eliminate the fewest options for remaining unassigned tasks, leaving maximum flexibility.
- **Forward Checking** (`_forward_check()`): Immediately after placing a task, scans all unassigned tasks; if any unassigned task drops to 0 valid placements, prunes the branch immediately without wasting recursion depth.

### Q38. What happens when `slot_scorer=None` vs. when a BBN scorer is provided?
**Answer:** When `slot_scorer=None` (`csp_only` mode), `scheduler.py` uses pure MCV + LCV + Forward Checking with zero changes to original behavior. When `slot_scorer` is supplied, `_backtrack()` stably sorts the LCV-ordered valid candidates by descending BBN score (`key=lambda item: -score`), so higher-comfort valid slots are explored first while ties retain LCV order.

### Q39. What is the time and space complexity of your CSP solver and BBN inference?
**Answer:**
- **BBN Inference (per candidate slot):** $O(1)$ constant time — strictly $2 \times 2 = 4$ hidden-state combinations (multiplied by duration $L \in \{1, 2\}$ for labs).
- **BBN Training (`train_bbn.py` MLE/Laplace):** $O(N)$ linear time in the number of training records ($N = 10{,}000$), finishing in a fraction of a second.
- **CSP Backtracking (worst case):** Exponential $O(d^n)$ where $n$ is the number of tasks and $d$ is the average domain size of `(slot, room)` pairs; however, MRV + Forward Checking + BBN ordering solve both our 12-session (`0` backtracks, ~81 ms) and 35-session (`0` backtracks, ~810 ms) datasets in milliseconds.
- **Space Complexity:** $O(n)$ recursion stack depth for CSP + $O(25)$ constant storage for the learned CPTs.

### Q40. How do you guarantee a timetable is 100% conflict-free even if the scheduler had a bug?
**Answer:** `timetable_utils.py:run_scheduling_pipeline()` runs `constraints.validate_timetable()` as an **independent post-scheduling auditor** after `generate_timetable()` returns. Even if a scheduler returned a corrupted assignment (verified explicitly in `tests/test_frontend_integration.py:test_10`), the pipeline rejects it and refuses to display or export an invalid timetable.

### Q41. How does the application detect when a previously generated timetable is outdated?
**Answer:** `timetable_utils.py:compute_config_signature(raw_data, use_bbn, bbn_mode)` computes a canonical SHA-256 hash of the entire dataset plus the active scheduling mode (`csp_only`, `heuristic`, `trained`). Whenever the user edits a slot, faculty availability, room, toggles **"Use BBN slot ranking"**, or switches between **Data-Trained BBN** and **Original Heuristic BBN**, the live signature no longer matches the stored signature, immediately flagging the displayed timetable as **Outdated** with a warning banner.

### Q42. What happens if `models/trained_bbn.json` is deleted, corrupted, or trained on fewer than 10,000 records?
**Answer:** `bbn.py:load_trained_bbn()` validates JSON integrity, all 25 CPT rows, probability bounds/sums, and enforces `training_records >= 10,000`. If invalid or missing, it raises `TrainedBBNLoadError`. The pipeline returns `stage_failed = "BBN_MODEL_LOAD"` / `status_code = "TRAINED_BBN_UNAVAILABLE"` and the UI displays an explicit warning — it **never silently substitutes heuristic probabilities while claiming the model is trained** (verified by `tests/test_trained_bbn_integration.py:test_04`).

---

## Section 6: Challenging Professor Follow-Up Questions (Q43–Q50)

### Q43. *"Your Trained BBN accuracy is 67.88% — isn't that low compared to 95% ML models?"*
**Answer:** That 67.88% accuracy is **honest and theoretically expected**, not a bug! Even the true underlying data-generating process is stochastic: when two people experience an afternoon medium-load lab, roughly 52% rate it comfortable and 48% rate it uncomfortable. No classifier using only the 4 observable slot features can exceed the **Bayes optimal accuracy ceiling** (~68–70% here) without data leakage or fabricating deterministic rules. More importantly, for slot ranking inside a CSP, **probability calibration (`ECE = 0.0088`)**, **Brier score (`0.2085`)**, and **ROC-AUC (`0.6578`)** prove the model learns genuine probabilistic rankings rather than memorizing noise.

### Q44. *"Why did Trained BBN and Heuristic BBN produce the exact same timetable on `sample_data.json` and `demanding_sample_data.json`?"*
**Answer:** Great observation — and we documented this transparently in `models/evaluation_metrics.json` and the UI! The CSP only uses BBN scores to **sort** valid candidates from best to worst. Because our trained CPTs preserve the same monotonic preference order as the heuristic CPTs (`morning > midday > afternoon`, `light > medium > heavy`, `afternoon lab > afternoon lecture`), the top-ranked valid slot at each decision step is identical on these two datasets (`9 morn / 3 mid / 0 aft` on 12 sessions; `21 morn / 12 mid / 2 aft` on 35 sessions). The trained model's concrete advantage is **3.16× better probability calibration (`ECE 0.0088 vs 0.0278`)** and **adaptability**: if a real college survey showed that students actually preferred midday over early 8 AM mornings, retraining `train_bbn.py` would immediately flip the scheduler's slot placements without changing a single line of code.

### Q45. *"Since you used synthetic data, does this prove your model works in a real university?"*
**Answer:** **No — and we explicitly state this everywhere in the project.** Synthetic data proves that our **data-validation, leakage-free grouped splitting, 10,000-row parameter learning, calibration evaluation, and CSP integration pipeline** works end-to-end mathematically and programmatically. Proving real-world scheduling effectiveness requires collecting empirical student and faculty preference records from an actual institution (which our `train_bbn.py` can ingest directly via MLE or latent EM). We also note that professor approval is required for academic acceptance of the synthetic dataset.

### Q46. *"Why didn't you just download ITC 2019 XML files and train your BBN on them?"*
**Answer:** We checked ITC 2019 (`itc2019.org`, 30 XML instances across 10 universities). ITC 2019 provides rooms, courses, student enrollments, and administrative soft-penalty weights, **not** observed `StudentComfort`, `FacultyComfort`, or `SlotQuality` ratings. If we had written `if period >= 4: SlotQuality = "poor"` on top of ITC 2019, we would have fabricated synthetic target labels while falsely claiming real-world labels. Being transparent about our synthetic fallback is scientifically more honest and lets us swap in real survey data cleanly later.

### Q47. *"What if a user passes 8,000 training rows + 2,500 validation + 2,500 test = 13,000 total rows — will `train_bbn.py` accept it?"*
**Answer:** **No.** `train_bbn.py` enforces `len(train_records) >= 10,000` strictly on the training partition alone, excluding validation and testing rows. If fewer than 10,000 valid training records are present, it raises a `ValueError` and refuses to save a `TRAINED` artifact (verified by `tests/test_bbn_training.py:test_04`).

### Q48. *"Why does your BBN have 25 CPT rows instead of 54 or 128?"*
**Answer:** Because the DAG factors conditional dependencies:
- `StudentComfort` has 3 parents (`3 × 2 × 3 = 18` rows).
- `FacultyComfort` has 1 parent (`3` rows).
- `SlotQuality` has 2 binary parents (`2 × 2 = 4` rows).
- Total = $18 + 3 + 4 = 25$ rows (vs. $2^7 - 1 = 127$ parameters for an unstructured full joint distribution). This compact factorization prevents data sparsity and improves statistical efficiency.

### Q49. *"Why not train the BBN every time the Streamlit website reloads?"*
**Answer:** Streamlit re-runs `app.py` on every widget click. Retraining on 10,000 CSV rows on every click would waste CPU/latency and blur offline training from online inference. Instead, `train_bbn.py` trains offline once and saves `models/trained_bbn.json`; `bbn.py:load_trained_bbn()` loads and mtime-caches the JSON artifact in milliseconds.

### Q50. *"What are the main limitations of your current system, and how would you extend it?"*
**Answer:**
1. **Synthetic training data:** Needs real institutional student/faculty survey feedback to validate real-world human preferences.
2. **Greedy slot ranking without global soft-cost optimization:** BBN orders candidates at each backtracking step (finding the first high-scoring feasible schedule quickly), rather than running Branch-and-Bound over all feasible timetables to guarantee the global soft-score optimum.
3. **Static 3-tier time/load bucketing:** Could be expanded to capture back-to-back fatigue gaps, building walking distances, or individual instructor time-of-day preferences.
4. **No lunch-break or multi-section lab split constraints yet:** Can be cleanly added as extra predicates in `constraints.py`.

---

## Section 7: Code Walkthrough & Live Website Demo Guide (Q51–Q55)

### Q51. Walk me through what happens from raw data to a rendered timetable when a user clicks "Generate Timetable".
**Answer:**
1. `app.py` reads the active dataset (`manager.raw_data`) and mode (`csp_only`, `heuristic`, or `trained`).
2. `timetable_utils.py:run_scheduling_pipeline()` validates and normalizes the data via `data.py:load_and_normalize_dict()`.
3. For `trained` mode, `bbn.resolve_bbn_model("trained")` loads and validates `models/trained_bbn.json` (confirming `>= 10,000` training rows) and creates `slot_scorer = bbn.make_slot_scorer(model)`.
4. `scheduler.py:generate_timetable()` executes Recursive Backtracking with MCV, LCV, BBN candidate re-ranking, and Forward Checking.
5. `constraints.py:validate_timetable()` audits the returned timetable for zero hard-constraint violations.
6. `bbn.evaluate_timetable_sessions()` computes per-session and average BBN scores, and `app.py` renders the color-coded Weekly Timetable Grid and CSV download button.

### Q52. How did you verify software quality and prevent regressions?
**Answer:** We maintain **61 automated unit & integration tests** (`python -m unittest discover -s tests -v`), comprising all **44 original tests** (`test_constraints.py`, `test_scheduler.py`, `test_frontend_integration.py`, `test_bbn.py` — completely untouched!) plus **17 new tests** across `test_bbn_training.py`, `test_bbn_evaluation.py`, and `test_trained_bbn_integration.py` (including an end-to-end Streamlit `AppTest` smoke test verifying all 8 pages render cleanly with zero exceptions).

### Q53. How can you prove live to the professor that 10,000 training records were genuinely used?
**Answer:** Two live checks:
1. **In the terminal:** Run `python train_bbn.py --alpha 1.0 --seed 42` followed by `python evaluate_bbn.py`, showing live console output with `10,000` training rows, `2,500` validation rows, `2,500` testing rows, SHA-256 checksums, 25 learned CPT rows, and held-out test metrics.
2. **In the website:** Open **BBN Model Training & Evaluation** in the left sidebar → inspect **Dataset Overview** (15,000 total / 10,000 train / 2,500 val / 2,500 test + downloadable CSVs), **Model Training & CPTs** (raw training counts like `1136 / 71` and Original vs. Trained deltas), and **Evaluation Dashboard** (live metrics from `models/evaluation_metrics.json`).

### Q54. How do you demonstrate the Live BBN Probability Calculator during the viva?
**Answer:** Open **Bayesian Network (BBN)** in the sidebar → scroll to **Live Interactive Slot Score Calculator**:
1. Select **`morning` + `lecture` + `light` + `light`** with **`Data-Trained BBN`** → shows **`0.8546`** (`85.5%`) and all 4 marginalization terms.
2. Switch the model dropdown to **`Original Heuristic BBN`** → immediately shifts to **`0.8822`** (`88.2%`), proving the app genuinely uses the learned parameters rather than hard-coded numbers.
3. Change inputs to **`afternoon` + `lecture` + `heavy` + `heavy`** → drops sharply to **`0.2814`** (Trained) / **`0.3282`** (Heuristic).

### Q55. How do you demonstrate all three scheduling modes side-by-side on the website?
**Answer:**
1. Open **Generate Timetable** in the sidebar and click **Compare All 3 Modes Side-by-Side** — shows `CSP Only` vs. `CSP + Heuristic BBN` vs. `CSP + Data-Trained BBN` with 0 hard conflicts, afternoon sessions dropping from `6 → 0`, and shared reference scores rising from `0.7611 → 0.8285` (Trained-Ref).
2. Click **Load Extended Benchmark (35s)** in the left sidebar and re-run **Compare All 3 Modes Side-by-Side** — shows afternoon sessions dropping from **`21 → 2` (`-90.5%`)** and max daily student-group load dropping from `5 → 4` across 35 sessions with 0 backtracks.
3. Toggle **Use BBN slot ranking** or switch **BBN Model Source** in the sidebar to demonstrate instant **Outdated Schedule** detection, then open **Results & Exports** to filter by Student Group / Faculty / Room and export the verified CSV.
