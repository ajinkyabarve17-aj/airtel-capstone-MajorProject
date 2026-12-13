"""Part C: statistical evidence on Part A's clean tickets and the agents file.

Usage: python part_c_stats.py
Writes outputs/descriptives.csv, outliers.csv, sampling.csv, clt.json, hypothesis_tests.csv,
confidence_intervals.csv, error_rates.csv.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    t = pd.read_csv("data/clean/tickets.csv")
    return t[t["resolution_hours"].notna()].reset_index(drop=True)      # 3,492 closed tickets


# ------------------------------------------------------------------ Task 1
def descriptives(h):
    return pd.DataFrame([
        ("n", int(len(h))),
        ("mean", round(h.mean(), 4)),
        ("median", round(h.median(), 4)),
        ("std_sample", round(h.std(ddof=1), 4)),
        ("std_population", round(h.std(ddof=0), 4)),
        ("skew", round(h.skew(), 4)),
        ("q1", round(h.quantile(0.25), 4)),
        ("q3", round(h.quantile(0.75), 4)),
    ], columns=["metric", "value"], dtype=object)


def outliers(h):
    q1, q3 = h.quantile(0.25), h.quantile(0.75)
    iqr = q3 - q1
    rows = [("iqr", k, int((h > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (h - h.mean()) / h.std(ddof=0)
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    return pd.DataFrame(rows, columns=["method", "parameter", "count"])


# ------------------------------------------------------------------ Task 2
def city_tvd(sample, population):
    p = population["city"].value_counts(normalize=True)
    s = sample["city"].value_counts(normalize=True).reindex(p.index, fill_value=0)
    return 0.5 * float((s - p).abs().sum())


def sampling(df):
    mu = df["resolution_hours"].mean()
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = [(name, len(s), round(abs(s["resolution_hours"].mean() - mu), 4), round(city_tvd(s, df), 4))
            for name, s in samples.items()]
    return pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"])


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical = values.std(ddof=0) / np.sqrt(50)
    empirical = means.std(ddof=1)
    return {
        "empirical_sd_of_means": round(float(empirical), 4),
        "theoretical_se": round(float(theoretical), 4),
        "ratio": round(float(empirical / theoretical), 4),
        "skew_of_means": round(float(pd.Series(means).skew()), 4),
        "skew_of_population": round(float(pd.Series(values).skew()), 4),
    }


# ------------------------------------------------------------------ Task 3
def decision(p):
    return "reject_H0" if p < ALPHA else "fail_to_reject_H0"


def hypothesis_tests(df, agents):
    rows = []
    h = df["resolution_hours"].to_numpy()

    # T1 one-sample t, H0: mean = 24
    n = len(h)
    t1 = (h.mean() - 24) / (h.std(ddof=1) / np.sqrt(n))
    p1 = 2 * stats.t.sf(abs(t1), n - 1)
    rows.append(("T1", "one-sample t: mean resolution hours = 24", t1, n - 1, p1))

    # T2 weekday against weekend, Welch standard error with n1 + n2 - 2 degrees of freedom
    dow = pd.to_datetime(df["created_at"]).dt.day_of_week
    wd, we = h[dow < 5], h[dow >= 5]
    n1, n2 = len(wd), len(we)
    se = np.sqrt(wd.var(ddof=1) / n1 + we.var(ddof=1) / n2)
    t2 = (wd.mean() - we.mean()) / se
    df2 = n1 + n2 - 2
    p2 = 2 * stats.t.sf(abs(t2), df2)
    rows.append(("T2", "two-sample t: weekday vs weekend mean resolution hours", t2, df2, p2))

    # T3 paired t on the 30 agents, before minus after the playbook training
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p3 = 2 * stats.t.sf(abs(t3), len(d) - 1)
    rows.append(("T3", "paired t: agent hours before vs after training", t3, len(d) - 1, p3))

    # T4 one-way ANOVA across the four metro cities
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f4, p4 = stats.f_oneway(*groups)
    rows.append(("T4", "one-way ANOVA: mean resolution hours equal in 4 metro cities", f4, len(groups) - 1, p4))

    # T5 chi-square test of independence: metro city by channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p5, dof5, _ = stats.chi2_contingency(table)
    rows.append(("T5", "chi-square: channel mix independent of metro city", chi2, dof5, p5))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["decision"] = out["p_value"].map(decision)
    return out


# ------------------------------------------------------------------ Task 4
def confidence_intervals(df):
    rows = []
    for c in METROS:
        x = df.loc[df["city"] == c, "resolution_hours"].to_numpy()
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
        rows.append((c, n, round(m, 4), round(m - half, 4), round(m + half, 4)))
    return pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"])


def error_rates(values):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        population = values - values.mean() + true_mean
        rng = np.random.default_rng(11)                       # fresh generator for each scenario
        crit = stats.t.ppf(0.975, n - 1)
        rejections = 0
        for _ in range(2000):
            x = rng.choice(population, size=n, replace=True)
            t = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
            rejections += abs(t) > crit
        rows.append((true_mean, n, rejections / 2000))
    return pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"])


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    agents = pd.read_csv("data/agents.csv")
    h = df["resolution_hours"]

    descriptives(h).to_csv("outputs/descriptives.csv", index=False)
    outliers(h).to_csv("outputs/outliers.csv", index=False)
    sampling(df).to_csv("outputs/sampling.csv", index=False)
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt(h.to_numpy()), f, indent=2)
    hypothesis_tests(df, agents).to_csv("outputs/hypothesis_tests.csv", index=False)
    confidence_intervals(df).to_csv("outputs/confidence_intervals.csv", index=False)
    error_rates(h.to_numpy()).to_csv("outputs/error_rates.csv", index=False)
    print("Part C outputs written for", len(df), "closed tickets")


if __name__ == "__main__":
    main()
