# Task 5 — Individual Project Hardening

**Project model:** `FashionMLP` from lab03 (`lab03/src/lab03_architectures.py`): 784 → 256 → 128 → 10 with ReLU and the same input normalisation (mean 0.2860, std 0.3530). It uses the same 12,000-image FashionMNIST training subset and is trained for 10 epochs with Adam (lr 1e-3, batch 64). Evaluation uses the full FashionMNIST test set (10,000 images).

- **Code:** `src/task5_project_hardening.py`
- **Results:** `results/task5_*.csv`, `results/task5_summary.json`, `results/figures/task5_before_after.png`

## 1. Corruption test

On top of the Task 1 corruptions, I added **small translations** of 2–3 px, with the empty area filled in black. FashionMNIST items are perfectly centred, but real product photos often are not.

| Slice | Accuracy before |
|---|---|
| clean | 85.8% |
| noise σ=0.1 / 0.2 | 85.1% / 83.4% |
| blur r=1 / 2 | 83.5% / 75.3% |
| brightness ×0.5 / ×1.5 | 76.5% / 85.6% |
| shift 2 px down | 72.0% |
| shift 2 px right | 53.6% |
| **shift 3 px diagonal** | **24.6%** |

## 2. Error-slice analysis

- **By corruption:** shifts are by far the worst slice. A 3-pixel diagonal shift drops accuracy from 85.8% to 24.6%. Next come strong blur (−10.5 pp) and darker images (×0.5, −9.2 pp).
- **By class (clean):** Coat (69.8%), Shirt (70.3%) and T-shirt/top (77.9%) are the weakest. Trouser, Sneaker and Bag are above 95%.
- **By class (worst slice):** with the 3 px shift, Pullover and Coat fall to **0.0%**, Trouser to 0.1% and Shirt to 4.6%.
- **Top confusions (clean):**

  | True → predicted | Count |
  |---|---|
  | T-shirt/top → Shirt | 179 |
  | Coat → Pullover | 163 |
  | Shirt → T-shirt/top | 110 |
  | Coat → Shirt | 94 |
  | Shirt → Pullover | 94 |

  All of these are look-alike upper-body garments.
- **Top confusions (3 px shift):** Trouser → Ankle boot (905 of 1,000 trousers), Ankle boot → Sandal (598), Dress → Ankle boot (522). After a shift, the model guesses from *where* the pixels are, not from the item's shape.
- **By image intensity:** the darkest quartile reaches 89.5%, Q2 88.4%, Q3 84.9% and the brightest quartile 80.3%. Large, bright garments such as coats, pullovers and shirts are harder than small dark items.

**Most serious weakness: no translation invariance.** An MLP treats each pixel as its own input. If an item moves by 2–3 pixels, the input vector is one the model has never seen, and accuracy collapses. Off-centre input is the most likely real-world failure, and it also causes the biggest drop.

## 3. Fix

The fix is data augmentation during training (`augment()` in the script). In every batch, 50% of the images get one random corruption:
- a random shift of −3…+3 px in x and y,
- Gaussian noise with σ ∈ [0, 0.2],
- blur with radius 1 or 2,
- brightness ×[0.5, 1.5].

Architecture, epochs, optimiser and seed (42) are unchanged, so the comparison is fair.

## 4. Before / after

| Slice | Before | After | Δ (pp) |
|---|---|---|---|
| clean | 85.8% | 86.1% | +0.4 |
| noise σ=0.1 | 85.1% | 85.7% | +0.6 |
| noise σ=0.2 | 83.4% | 84.3% | +1.0 |
| blur r=1 | 83.5% | 84.1% | +0.6 |
| blur r=2 | 75.3% | 79.5% | +4.2 |
| brightness ×0.5 | 76.5% | 78.3% | +1.7 |
| brightness ×1.5 | 85.6% | 86.1% | +0.5 |
| shift 2 px right | 53.6% | 74.8% | +21.3 |
| shift 2 px down | 72.0% | 79.0% | +7.0 |
| **shift 3 px diag** | **24.6%** | **67.0%** | **+42.4** |

- The worst slice improved from **24.6% to 67.0%**. Mean accuracy over the 9 corrupted slices rose from **71.1% to 79.9%**.
- Clean accuracy did **not** drop (85.8% → 86.1%), and every slice improved.
- **Trade-off between classes:**
  - Shirt fell from 70.3% to **55.3%** clean.
  - T-shirt/top rose from 77.9% to 87.9%, and Coat from 69.8% to 76.8%.
  - The augmented model moved the Shirt / T-shirt boundary.

## 5. Remaining risks and next steps
- **Shift is still the weakest slice** (67.0% at 3 px diagonal). Augmentation helps, but it cannot give an MLP real translation invariance. The proper fix is to switch to the lab03 **CNN** (`FashionCNN`), or to centre and crop items during pre-processing.
- **Shirt is now the weakest class** (55.3% clean). It needs more data or a class-weighted loss.
- **Not yet tested:**
  - rotation and scaling,
  - real photos instead of centred grey-scale thumbnails,
  - adversarial (FGSM/PGD) attacks on the project model.
- **Monitoring:** track accuracy per class and per input-quality slice, and add this corruption suite to CI so a new model version cannot silently lose robustness.
