# Hidden Technical Debt in this System (Task 6)

Following Reddi Ch. 13 and Sculley et al., "Hidden Technical Debt in Machine Learning Systems".

## 1. Training/serving skew: preprocessing constants live in code, not in the artifact
- **Where:** the standardisation `MEAN, STD = 0.2860, 0.3530` is hard-coded in `app/model.py`. Training (`scripts/train_and_export.py`), serving (`app/main.py`) and the drift reference all depend on it. The values are only *written* into `metadata.json`; the service never *reads* them back.
- **Why it is debt:**
  - If someone retrains with different normalisation, or edits the constant, nothing fails at load time.
  - The model keeps serving and simply becomes less accurate.
  - The failing CI run proves it. Changing the constants to 0.5/0.5 still passed **32 of 33 tests**, and the API happily returned predictions. Only the regression test noticed the drop from 91.7% to 88.2%.
  - A smaller mistake, less than 2 pp, would pass every test.
- **Fix:**
  - Make the artifact self-describing: the service reads mean/std, input range and class names from `metadata.json`, and refuses to start if they disagree with the code.
  - Better still, export preprocessing together with the model (TorchScript/ONNX graph with normalisation inside).
  - Add a test that compares the service output on a few "golden" images with the exact probabilities stored at release time.

## 2. Monitoring blind spots and a feedback loop with no labels
- **Where:** the drift monitor looks at **one hand-picked feature**, the mean pixel intensity per image. The accuracy rule assumes labelled feedback exists, but the service never receives true labels.
- **Why it is debt:**
  - **Input monitoring misses real drift.** Many important changes keep the mean brightness the same: rotated or off-centre items (the main weakness found in Lab 11), a new clothing style, or a class mix change such as many more shirts. These would not raise an alert at all.
  - **Input monitoring fires on harmless drift.** In the demonstration, PSI was > 3 but accuracy dropped by only 1–4 pp. Teams that see many such alarms learn to ignore them ("alert fatigue").
  - **The accuracy rule has no data source.** Without a labelling process it never fires in real use, so the most important retraining trigger exists only on paper.
  - **Thresholds and windows are frozen in code.** The 0.01 / 0.2 cut-offs, the 300-request window and the 3-day rule are configuration that nobody owns or re-validates.
  - Also, with ~300 samples, a normal day came close to the KS threshold (p = 0.028 on day 1). With larger windows, KS will alert on tiny, irrelevant differences.
- **Fix:**
  - Monitor several signals: a pixel histogram per position (or embeddings from the CNN's penultimate layer), the **prediction distribution**, and the **confidence distribution**. Low average confidence is a label-free warning.
  - Set up a small human-labelling loop, e.g. 1% of requests per day.
  - Store thresholds in versioned config and review them after every incident.

## Other debt noticed (smaller)
- **Logs.**
  - They are a local append-only JSONL file with no rotation, retention policy or central store.
  - With more than one uvicorn worker, several processes would write to the same file.
  - Input hashes are logged without the inputs, so drifted samples cannot be relabelled later.
- **Simulation backdoor.** The `x-simulated-time` header is accepted only when `SIMULATION_MODE=1`, but test-only code paths in production code are a classic source of bugs.
- **CI scope and dependencies.**
  - The workflow runs on every push for the whole repository, even when lab10 did not change.
  - The fixed 1,000-image regression set is also the only acceptance test, so the model is repeatedly "tuned" against it.
  - Dependencies use `>=` instead of exact pins, so a new PyTorch release can change behaviour without any code change.
