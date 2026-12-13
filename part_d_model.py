"""Part D: churn model, leakage check, model comparison, imbalance handling, threshold by money, scores.

Usage: python part_d_model.py   (reads outputs/subscriber_features.csv from Part B)
Every random choice uses 42.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
LEAKS = ["retention_offer_declined", "cancellation_reason"]
TARGET = "churned"

CONTACT_COST_INR = 500
RETAIN_RATE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]       # 0.10, 0.15, ..., 0.70


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")             # file order = subscriber_id order
    df["tickets_90d"] = df["tickets_90d"].fillna(0)                 # an empty count means no ticket
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    return df


def encode(df, columns):
    return pd.get_dummies(df[columns], columns=CATEGORICAL, drop_first=True).astype(float)


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def net_value(tp, fp, cost=CONTACT_COST_INR):
    return tp * RETAIN_RATE * RETAINED_VALUE_INR - (tp + fp) * cost


# ------------------------------------------------------------------ Task 2
def single_feature_auc(x, y):
    a = roc_auc_score(y, x)
    return max(a, 1 - a)


def leakage_scan(df):
    y = df[TARGET]
    cols = {c: df[c] for c in NUMERIC}
    cols["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    rows = []
    for name, x in cols.items():
        auc = single_feature_auc(x, y)
        rows.append((name, round(auc, 4), auc >= 0.90))
    return pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"])


def leakage_models(df, train_idx, test_idx, y):
    leaky = df.copy()
    leaky["cancellation_reason"] = leaky["cancellation_reason"].notna().astype(int)
    rows = []
    for variant, cols in [("clean", NUMERIC + CATEGORICAL), ("with_leaks", NUMERIC + CATEGORICAL + LEAKS)]:
        X = encode(leaky, cols)
        model = pipeline(lr()).fit(X.iloc[train_idx], y.iloc[train_idx])
        auc = roc_auc_score(y.iloc[test_idx], model.predict_proba(X.iloc[test_idx])[:, 1])
        coefs = np.abs(model[-1].coef_[0])
        largest = coefs.max()
        others = np.delete(coefs, coefs.argmax())
        rows.append((variant, round(auc, 4), round(float(largest), 4), round(float(np.median(others)), 4)))
    return pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                       "median_abs_other_coefficients"])


# ------------------------------------------------------------------ Task 3
def model_zoo():
    return {
        "lr": lr(),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=SEED),
    }


def compare_models(X_train, y_train):
    rows = []
    for name, model in model_zoo().items():
        r = cross_validate(pipeline(model), X_train, y_train, cv=cv(),
                           scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append({
            "model": name,
            "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
            "cv_auc_mean": auc_m, "cv_auc_std": auc_s,
            "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
            "cv_accuracy_mean": r["test_accuracy"].mean(),
            "train_accuracy_mean": r["train_accuracy"].mean(),
            "fit_seconds_mean": r["fit_time"].mean(),
        })
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ Task 4
def scores(y_true, proba, cut=0.5):
    pred = (proba >= cut).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, proba)}


def imbalance(X_train, y_train, X_test, y_test):
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X_train)
    Xtr, Xte = prep.transform(X_train), prep.transform(X_test)
    rows, smote_counts = [], None

    m = lr().fit(Xtr, y_train)
    rows.append({"strategy": "none", **scores(y_test, m.predict_proba(Xte)[:, 1])})

    m = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced").fit(Xtr, y_train)
    rows.append({"strategy": "class_weight_balanced", **scores(y_test, m.predict_proba(Xte)[:, 1])})

    Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)          # training rows only
    smote_counts = (len(ys), int(ys.sum()))
    m = lr().fit(Xs, ys)
    rows.append({"strategy": "smote", **scores(y_test, m.predict_proba(Xte)[:, 1])})
    return pd.DataFrame(rows).round(4), smote_counts


# ------------------------------------------------------------------ Task 5
def threshold_table(y_test, proba, cost=CONTACT_COST_INR):
    rows = []
    y = np.asarray(y_test)
    for t in THRESHOLDS:
        contact = proba >= t
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4), "net_value_inr": round(net_value(tp, fp, cost), 2)})
    return pd.DataFrame(rows)


def best_row(table, column):
    """Row with the highest value; on a tie the lower threshold (the table is sorted by threshold)."""
    return table.loc[table[column].idxmax()]


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load()
    y = df[TARGET]
    X = encode(df, NUMERIC + CATEGORICAL)                       # 12 columns, encoded before the split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    train_idx = df.index.get_indexer(X_train.index)
    test_idx = df.index.get_indexer(X_test.index)

    # Task 1
    lazy = np.zeros(len(y_test), dtype=int)
    split = {"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
             "test_churners": int(y_test.sum()), "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
             "lazy_recall": round(recall_score(y_test, lazy), 4)}

    # Task 2
    leakage_scan(df).to_csv("outputs/leakage_scan.csv", index=False)
    leakage_models(df, train_idx, test_idx, y).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # Task 3 (clean features only from here on)
    compare_models(X_train, y_train).to_csv("outputs/model_comparison.csv", index=False)

    # Task 4
    imb, (smote_rows, smote_churners) = imbalance(X_train, y_train, X_test, y_test)
    imb.to_csv("outputs/imbalance_comparison.csv", index=False)
    split["smote_train_rows"] = smote_rows
    split["smote_train_churners"] = smote_churners
    with open("outputs/split_and_baseline.json", "w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)

    # Task 5
    model = pipeline(lr()).fit(X_train, y_train)
    proba_test = model.predict_proba(X_test)[:, 1]
    table = threshold_table(y_test, proba_test)
    table.to_csv("outputs/threshold_table.csv", index=False)
    by_money, by_f1 = best_row(table, "net_value_inr"), best_row(table, "f1")
    chosen = {"threshold": float(by_money["threshold"]), "net_value_inr": float(by_money["net_value_inr"]),
              "f1_optimal_threshold": float(by_f1["threshold"]),
              "net_value_at_f1_optimal_inr": float(by_f1["net_value_inr"])}
    with open("outputs/chosen_threshold.json", "w", encoding="utf-8") as f:
        json.dump(chosen, f, indent=2)

    # sensitivity for README D-4: the same 13 thresholds with the contact cost doubled
    doubled = threshold_table(y_test, proba_test, cost=2 * CONTACT_COST_INR)
    sens = pd.DataFrame({"threshold": table["threshold"], "net_value_inr_cost_500": table["net_value_inr"],
                         "net_value_inr_cost_1000": doubled["net_value_inr"]})
    sens.to_csv("outputs/threshold_cost_sensitivity.csv", index=False)

    # Task 6
    coefs = pd.DataFrame({"feature": X.columns, "coefficient": np.round(model[-1].coef_[0], 4)})
    coefs.to_csv("outputs/lr_coefficients.csv", index=False)

    oof = cross_val_predict(pipeline(lr()), X, y, cv=cv(), method="predict_proba")[:, 1]
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    out = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(oof, 4), "risk_band": band})
    out.to_csv("outputs/churn_scores.csv", index=False)
    order = ["High", "Medium", "Low"]
    summary = {
        "oof_roc_auc": round(roc_auc_score(y, oof), 4),
        "threshold": T,
        "rows_per_band": {b: int((band == b).sum()) for b in order},
        "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in order},
    }
    with open("outputs/churn_scores_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({"split": split, "chosen": chosen, "summary": summary}, indent=2))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("Part D finished in %.1f s" % (time.time() - t0))
