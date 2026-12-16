# Lab 11: Robust, Secure and Responsible AI

**Reading:** Reddi — Ch. 15 Robust AI (§15.4), Ch. 16 Security & Privacy (§§16.4–16.7), Ch. 17 Responsible AI (§§17.2–17.7).

## How to run

From the repository root:

```bash
pip install -r requirements.txt
python lab11/src/run_all.py           # all tasks (~4 min on CPU)
# or one task, e.g.
python lab11/src/task3_fairness.py
```

| File | Content |
|---|---|
| `src/common.py` | data loading, models, training, FGSM, corruption functions |
| `src/task1_corruptions.py` | Task 1: noise / blur / brightness robustness curves |
| `src/task2_fgsm.py` | Task 2: FGSM attack and adversarial training |
| `src/task3_fairness.py` | Task 3: fairness on Adult + mitigation |
| `model_card.md` | Task 4: model card |
| `src/task5_project_hardening.py`, `report/project_hardening.md` | Task 5: project hardening |
| `src/task6_bitflips.py` | Task 6 (stretch): bit flips in int8 weights |
| `results/` | CSV / JSON results, `run_log.txt`; figures are in `results/figures/` |

**Data.**
- Tasks 1, 2 and 6 use the 5,000-image MNIST subset bundled in `mlxtend` (500 per digit, split 4,000 train / 1,000 test, no download needed).
- Task 3 uses UCI Adult, downloaded automatically into `lab11/data/`.
- Task 5 uses FashionMNIST, downloaded by torchvision as in lab03.
- `data/` and saved models (`models/`) are git-ignored. All seeds are fixed to 42.

---

## Task 1 — Corruption robustness (baseline CNN, MNIST)

Model: 2 conv layers (32, 64) + FC 128 + FC 10, dropout 0.25, trained 8 epochs. Clean test accuracy is **96.9%**.

| Corruption | Severity → accuracy |
|---|---|
| Gaussian noise σ | 0: 96.9% · 0.05: 96.8% · 0.1: 96.8% · 0.2: 96.7% |
| Blur radius | 0: 96.9% · 1: 96.5% · **2: 90.4%** |
| Brightness factor | 0.5: 96.1% · 0.75: 96.8% · 1.0: 96.9% · 1.25: 96.6% · 1.5: 96.6% |

![robustness curves](../results/figures/task1_robustness_curves.png)
![examples](../results/figures/task1_corruption_examples.png)

**Observations.**
- The CNN is almost insensitive to noise up to σ = 0.2 and to brightness changes. Max-pooling and ReLU ignore small additive noise, and scaling the brightness keeps the shape of the digit.
- Blur is the damaging corruption: at radius 2 the strokes merge and accuracy loses 6.5 pp.

## Task 2 — FGSM attack and adversarial training

`x_adv = clip(x + ε · sign(∇x L), 0, 1)`. The defence trains on batches that are 50% clean and 50% FGSM examples (ε = 0.03), generated on the fly from the current model. On a 1,000-image test set a difference of 0.1 pp is a single image, so each model is trained with **3 seeds (42, 1, 2)** and the table shows mean ± std. As an extra (not required) experiment, I also trained a model with ε = 0.1.

| ε (attack) | Baseline | Adv. trained ε=0.03 (task) | Adv. trained ε=0.1 (extra) |
|---|---|---|---|
| 0 (clean) | 97.10 ± 0.26% | 97.07 ± 0.25% | 97.40 ± 0.36% |
| 0.01 | 96.60 ± 0.44% | 96.67 ± 0.12% | 97.17 ± 0.12% |
| 0.02 | 96.03 ± 0.25% | 96.30 ± 0.10% | 96.87 ± 0.15% |
| 0.05 | 93.30 ± 0.92% | 93.97 ± 0.45% | 95.70 ± 0.87% |
| 0.10 | 83.10 ± 2.09% | 86.27 ± 0.76% | 91.83 ± 1.00% |

Per-seed values are in `results/task2_fgsm_all_seeds.csv`.

![fgsm](../results/figures/task2_fgsm_curves.png)
![adv examples](../results/figures/task2_adversarial_examples.png)

**Clean vs robust trade-off.**
- **Clean accuracy:** with ε = 0.03, adversarial training costs essentially nothing on clean data (97.10% → 97.07%, −0.03 pp, well inside the seed noise of ±0.25 pp).
- **Robust accuracy:** the gain grows with attack strength, reaching +0.7 pp at ε = 0.05 and **+3.2 pp at ε = 0.1**. Variance across seeds also drops (std 2.1 → 0.8 pp at ε = 0.1).
- **Stronger training:** training with ε = 0.1 gives **+8.7 pp** at ε = 0.1, and clean accuracy is still not lower.

**Why there is no visible clean-accuracy cost here.**
- The textbook trade-off is that robustness costs clean accuracy, because the model must keep the same prediction inside an ε-ball and so learns smoother, less detailed features.
- On MNIST with small ε and only 4,000 training images, adversarial examples mainly act as **data augmentation and regularisation**, so the cost does not show up.
- The trade-off becomes clear on harder data (CIFAR-10, ImageNet), with larger ε (e.g. 0.3 on MNIST), or with stronger attacks such as PGD.
- The real costs we do pay are:
  - **slower training**, because every batch needs an extra forward/backward pass to build the FGSM examples;
  - robustness only to the attack we trained on. FGSM is a weak single-step attack, so the model should also be checked against PGD.

## Task 3 — Fairness on the Adult dataset

Logistic regression on numeric + one-hot categorical features. **`sex` and `race` are not model inputs**; they are used only for evaluation and for the mitigations. Rows with missing values are dropped, leaving 30,162 train and 15,060 test rows.

**Per-group metrics (baseline, test set)**

| Attribute | Group | n | Accuracy | Positive rate | TPR | FPR |
|---|---|---|---|---|---|---|
| sex | Female | 4,913 | 92.7% | 0.083 | 0.542 | 0.024 |
| sex | Male | 10,147 | 80.9% | 0.258 | 0.608 | 0.101 |
| race | Amer-Indian-Eskimo | 149 | 91.3% | 0.094 | 0.526 | 0.031 |
| race | Asian-Pac-Islander | 408 | 83.6% | 0.250 | 0.645 | 0.084 |
| race | Black | 1,411 | 90.7% | 0.094 | 0.506 | 0.039 |
| race | Other | 122 | 86.9% | 0.098 | 0.417 | 0.020 |
| race | White | 12,970 | 84.0% | 0.213 | 0.603 | 0.077 |

**Summary and mitigations**

| Method | Accuracy | DPD sex | EOD sex | DPD race | EOD race |
|---|---|---|---|---|---|
| Baseline | **84.72%** | 0.175 | **0.077** | 0.156 | 0.228 |
| Reweighting (sex) | 84.10% | 0.093 | 0.122 | 0.140 | 0.120 |
| Per-group thresholds (sex) | 82.46% | **0.002** | 0.309 | **0.125** | **0.112** |

DPD = max positive rate − min positive rate. EOD = max(TPR diff, FPR diff). Full table: `results/task3_fairness_per_group.csv`.

![fairness](../results/figures/task3_fairness_tradeoff.png)

**Findings and trade-off.**
- **Removing sex from the inputs is not enough.** Men receive a positive prediction 3× more often than women (0.258 vs 0.083). `relationship` (Husband/Wife) and `marital_status` act as proxies for sex.
- **Reweighting (Kamiran & Calders),** `w = P(group)·P(y) / P(group, y)`, almost halves DPD by sex (0.175 → 0.093) for only −0.6 pp accuracy, and it does not need sex at prediction time. EOD by sex rises from 0.077 to 0.122, because the TPR for women now exceeds the TPR for men.
- **Per-group thresholds** equalise positive rates almost exactly (DPD 0.002), but they cost 2.3 pp accuracy and make equalized odds much worse (EOD 0.309; TPR for women 0.82 vs 0.51 for men). This shows that **demographic parity and equalized odds conflict** when base rates differ between groups (11% vs 31% of women and men earn >50K in the data). Using sex at decision time can also be legally problematic.
- Race groups other than White are small (122–1,411), so their metrics are noisy.
- Chosen mitigation: **reweighting**, as the better overall balance.

## Task 4 — Model card

See [`model_card.md`](../model_card.md). It covers intended use, data, metrics, limitations and ethical considerations for the Adult classifier, plus an appendix for the MNIST CNN.

## Task 5 — Individual project hardening

Full notes are in [`project_hardening.md`](project_hardening.md). Project model: **`FashionMLP` from lab03** (FashionMNIST).

- **Corruption test and error-slice analysis:**
  - The most serious weakness is **translation**: a 2 px right shift drops accuracy from 85.8% to 53.6%, and a 3 px diagonal shift to 24.6%. For example, 905 of 1,000 trousers become "Ankle boot".
  - The weakest classes on clean data are Coat, Shirt and T-shirt/top.
- **Fix:** augmented training, where 50% of each batch gets a random shift (±3 px), noise, blur or brightness change.
- **Result:**
  - The worst slice improved from 24.6% to **67.0%**.
  - Mean accuracy on the corrupted slices rose from 71.1% to **79.9%**.
  - Clean accuracy rose from 85.8% to 86.1%.
  - Trade-off: Shirt accuracy fell from 70.3% to 55.3%.

![task5](../results/figures/task5_before_after.png)

## Task 6 — Optional stretch: bit flips in int8 weights

The CNN weights are quantized to symmetric per-tensor int8 (accuracy unchanged: 96.9%). Then one bit position is flipped in a random 0.5% / 2% / 5% of all weights (3 trials each).

| Bit | 0.5% flipped | 2% flipped | 5% flipped |
|---|---|---|---|
| 0–4 (low bits) | ≈ 96.8–97.0% | ≈ 96.8–96.9% | ≈ 96.6–97.0% |
| 5 | 96.8% | 96.6% | 96.5% |
| 6 | 96.8% | 96.7% | 96.2% |
| **7 (sign)** | 96.7% | **95.2%** | **86.8%** (worst trial 75.1%) |

![bitflips](../results/figures/task6_bitflips.png)

- **The sign bit (bit 7) hurts by far the most.** In two's complement, flipping it changes a small weight like +3 into −125: a jump of 128 quantization steps, i.e. a large weight of the wrong sign.
- Low bits change a weight by only 1–16 steps, which the network tolerates.
- Protecting only the most significant bits (e.g., ECC or parity on the MSB) would remove most of the risk.

## Conclusions
- Robustness must be measured per corruption type. The CNN shrugs off noise and brightness but not blur, while the MLP project model is badly broken by small shifts.
- Adversarial training (ε = 0.03) improved robustness at ε = 0.1 by +3.2 pp at almost no clean-accuracy cost on MNIST. The cost of the trade-off here is mainly extra training time and robustness limited to the trained attack.
- Fairness metrics can contradict each other. Choosing which one to optimise is an ethical and application decision, not a purely technical one.
