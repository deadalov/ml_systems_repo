# Model Card — Adult Income Classifier (Lab 11)

## Model details
- **Type:** Logistic regression (scikit-learn `LogisticRegression`, max_iter=2000) inside a pipeline with `StandardScaler` (numeric) and `OneHotEncoder` (categorical).
- **Task:** binary classification — predict whether annual income is `>50K` USD.
- **Features used:** age, education_num, capital_gain, capital_loss, hours_per_week, workclass, marital_status, occupation, relationship, native_country.
- **Not used as features:** `sex`, `race` (kept only for fairness evaluation), `fnlwgt` (census sampling weight), `education` (duplicate of `education_num`).
- **Decision threshold:** 0.5 (baseline). A fairness-mitigated variant with per-group thresholds is described below.
- **Code:** `src/task3_fairness.py`. Author: Abdulla Kaldybek, Lab 11, December 2026.

## Intended use
- **Intended:** teaching and research — studying group-level performance and fairness metrics and how mitigations change them.
- **Out of scope:** any real decision about people: hiring, credit, salary, insurance, housing, benefits or targeting. The model must not be used to rank or screen real individuals.

## Data
- **Dataset:** UCI Adult (Census Income), 1994 US Census extract.
- **Split:** official `adult.data` (train) / `adult.test` (test). Rows with missing values (`?`) removed → **30,162 train / 15,060 test**.
- **Label balance:** 24.9% positive (`>50K`) in train.
- **Group sizes in test:** Male 10,147 / Female 4,913; White 12,970, Black 1,411, Asian-Pac-Islander 408, Amer-Indian-Eskimo 149, Other 122.

## Metrics (test set)

| Method | Accuracy | DPD (sex) | EOD (sex) | DPD (race) | EOD (race) |
|---|---|---|---|---|---|
| Baseline | **84.72%** | 0.175 | **0.077** | 0.156 | 0.228 |
| Reweighting (sex) | 84.10% | 0.093 | 0.122 | 0.140 | 0.120 |
| Per-group thresholds (sex) | 82.46% | **0.002** | 0.309 | **0.125** | **0.112** |

DPD = max positive rate − min positive rate. EOD = max(TPR difference, FPR difference). Full per-group table: `results/task3_fairness_per_group.csv`.

Baseline per-group (sex): Female — accuracy 92.7%, positive rate 8.3%, TPR 0.54, FPR 0.02; Male — accuracy 80.9%, positive rate 25.8%, TPR 0.61, FPR 0.10.

## Limitations
- **Old data:** the 1994 census does not reflect today's incomes, inflation or labour market. The `>50K` threshold is not adjusted for inflation.
- **Proxies:** removing `sex` and `race` does not remove their influence. `relationship` (Husband/Wife) and `marital_status` are strong proxies for sex, so the model still gives very different positive rates to men and women.
- **Small groups:** "Other" (122) and "Amer-Indian-Eskimo" (149) have few test samples, so their TPR/FPR are noisy (a few people change the value by several points).
- **Binary and coarse attributes:** sex is recorded as binary and race in five broad categories; this hides people who do not fit these categories and differences inside groups.
- **Simple model:** a linear model; accuracy (~85%) is typical for Adult but not state of the art.
- **Fairness metrics conflict:** forcing equal positive rates (demographic parity) made equalized odds much worse (EOD 0.077 → 0.309). No single mitigation satisfies all fairness definitions at once.

## Ethical considerations
- The model learns historical inequality in the census (e.g., the gender pay gap). Predicting income "accurately" means reproducing that inequality.
- Lower error for women (92.7% vs 80.9%) is mostly because the model predicts "≤50K" for almost all women — high accuracy here is not the same as fair treatment (TPR for women 0.54 vs 0.61 for men).
- Per-group thresholds need the sensitive attribute **at decision time**; this can be illegal (disparate treatment) in some domains such as credit or employment. Reweighting only needs it at training time.
- Which fairness metric matters depends on the application and should be chosen together with the people affected, not only by the developer.
- Any deployment would need human review, an appeals process, regular audits per group, and a fresh, representative dataset.

## Recommendation
Use only for education. If a mitigated version is needed, **reweighting** is the more balanced choice here: it roughly halves DPD by sex (0.175 → 0.093) and lowers EOD by race (0.228 → 0.120) at a cost of only 0.6 pp accuracy, without using sex at prediction time.

---

## Appendix — MNIST CNN used in tasks 1, 2 and 6
- **Model:** 2 conv layers (32, 64) + max-pool + FC 128 + FC 10, dropout 0.25 (`SmallCNN` in `src/common.py`).
- **Data:** 5,000-image MNIST subset bundled in `mlxtend` (500 per digit) → 4,000 train / 1,000 test.
- **Clean accuracy (mean of 3 seeds):** 97.1% (baseline), 97.1% (adversarially trained, eps = 0.03).
- **Robustness:** see `report/README.md` (Task 1 and Task 2). Not robust to strong blur (90.4% at radius 2) or FGSM eps = 0.1 (83.1% baseline, 86.3% after adversarial training).
- **Intended use:** teaching robustness testing on handwritten digits only. Not tested on real scanned documents, other alphabets, or larger perturbations.
