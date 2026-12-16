"""Task 3 [20]: fairness on the UCI Adult dataset.
Sensitive attributes (sex, race) are NOT model features - evaluation only.
Metrics per group: accuracy, positive rate, TPR, FPR.
DPD = max positive rate - min positive rate
EOD = max(TPR difference, FPR difference)
Mitigations: (A) reweighting (Kamiran & Calders), (B) per-group thresholds.
Output: results/task3_*.csv + figure."""
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import DATA_DIR, RESULTS_DIR, FIG_DIR, save_json

COLS = ["age", "workclass", "fnlwgt", "education", "education_num",
        "marital_status", "occupation", "relationship", "race", "sex",
        "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
SENSITIVE = ["sex", "race"]
NUM = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
CAT = ["workclass", "marital_status", "occupation", "relationship", "native_country"]


def load_adult():
    out = []
    for fname, skip in [("adult.data", 0), ("adult.test", 1)]:
        path = DATA_DIR / fname
        if not path.exists():
            DATA_DIR.mkdir(exist_ok=True)
            urllib.request.urlretrieve(UCI + fname, path)
        df = pd.read_csv(path, names=COLS, skiprows=skip, skipinitialspace=True,
                         na_values="?")
        df["income"] = df["income"].str.replace(".", "", regex=False)
        out.append(df.dropna().reset_index(drop=True))
    train, test = out
    for d in (train, test):
        d["y"] = (d["income"] == ">50K").astype(int)
    return train, test


def group_metrics(y, yhat, groups):
    rows = []
    for g in sorted(groups.unique()):
        m = (groups == g).values
        yt, yp = y[m], yhat[m]
        rows.append({
            "group": g, "n": int(m.sum()),
            "accuracy": (yt == yp).mean(),
            "positive_rate": yp.mean(),
            "TPR": yp[yt == 1].mean() if (yt == 1).any() else np.nan,
            "FPR": yp[yt == 0].mean() if (yt == 0).any() else np.nan,
        })
    return pd.DataFrame(rows)


def fairness_summary(gm):
    dpd = gm.positive_rate.max() - gm.positive_rate.min()
    tpr_d = gm.TPR.max() - gm.TPR.min()
    fpr_d = gm.FPR.max() - gm.FPR.min()
    return {"DPD": dpd, "TPR_diff": tpr_d, "FPR_diff": fpr_d, "EOD": max(tpr_d, fpr_d)}


def make_model():
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def reweighting_weights(df, attr):
    """Kamiran & Calders: w(g, y) = P(g) * P(y) / P(g, y)."""
    p_g = df[attr].value_counts(normalize=True)
    p_y = df["y"].value_counts(normalize=True)
    p_gy = df.groupby([attr, "y"]).size() / len(df)
    return df.apply(lambda r: p_g[r[attr]] * p_y[r["y"]] / p_gy[(r[attr], r["y"])],
                    axis=1).values


def group_thresholds(scores, groups, target_rate):
    """Per-group threshold so each group has the same positive rate
    (demographic-parity post-processing), fitted on the training set."""
    th = {}
    for g in groups.unique():
        s = scores[(groups == g).values]
        th[g] = np.quantile(s, 1 - target_rate)
    return th


def apply_thresholds(scores, groups, th):
    return np.array([int(s >= th[g]) for s, g in zip(scores, groups)])


def main():
    train, test = load_adult()
    feats = NUM + CAT            # sex and race deliberately excluded
    ytr, yte = train.y.values, test.y.values
    print(f"train={len(train)}  test={len(test)}  positive rate={ytr.mean():.3f}")

    # ---- baseline -------------------------------------------------------
    base = make_model().fit(train[feats], ytr)
    s_te = base.predict_proba(test[feats])[:, 1]
    s_tr = base.predict_proba(train[feats])[:, 1]
    yhat_base = (s_te >= 0.5).astype(int)

    all_tables, summary = [], []

    def record(method, yhat):
        for attr in SENSITIVE:
            gm = group_metrics(yte, yhat, test[attr])
            gm.insert(0, "attribute", attr)
            gm.insert(0, "method", method)
            all_tables.append(gm)
            fs = fairness_summary(gm)
            summary.append({"method": method, "attribute": attr,
                            "overall_accuracy": (yhat == yte).mean(),
                            "overall_positive_rate": yhat.mean(), **fs})

    record("baseline", yhat_base)

    # ---- mitigation A: reweighting on sex ----------------------------------
    w = reweighting_weights(train, "sex")
    rw = make_model().fit(train[feats], ytr, clf__sample_weight=w)
    record("reweighting(sex)", rw.predict(test[feats]))

    # ---- mitigation B: per-group thresholds on sex --------------------------
    target = (s_tr >= 0.5).mean()
    th = group_thresholds(s_tr, train["sex"], target)
    yhat_th = apply_thresholds(s_te, test["sex"], th)
    record("group_thresholds(sex)", yhat_th)
    save_json({k: float(v) for k, v in th.items()}, "task3_group_thresholds.json")

    tables = pd.concat(all_tables, ignore_index=True)
    summ = pd.DataFrame(summary)
    tables.round(4).to_csv(RESULTS_DIR / "task3_fairness_per_group.csv", index=False)
    summ.round(4).to_csv(RESULTS_DIR / "task3_fairness_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(tables.round(3).to_string(index=False))
    print(summ.round(4).to_string(index=False))

    # ---- figure ---------------------------------------------------------------
    s = summ[summ.attribute == "sex"].set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    methods = list(s.index)
    x = np.arange(len(methods))
    axes[0].bar(x - 0.2, s.DPD, 0.4, label="DPD", color="#c0392b")
    axes[0].bar(x + 0.2, s.EOD, 0.4, label="EOD", color="#e59866")
    axes[0].set_xticks(x, methods, fontsize=8)
    axes[0].set_title("Fairness gaps by sex (lower is fairer)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, s.overall_accuracy * 100, color="#2a6fbb")
    for xi, v in zip(x, s.overall_accuracy * 100):
        axes[1].text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=9)
    axes[1].set_ylim(75, 90)
    axes[1].set_xticks(x, methods, fontsize=8)
    axes[1].set_title("Overall test accuracy, %")
    axes[1].grid(axis="y", alpha=0.3)
    fig.suptitle("Task 3 - Adult: fairness vs accuracy trade-off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "task3_fairness_tradeoff.png", dpi=150)


if __name__ == "__main__":
    main()
