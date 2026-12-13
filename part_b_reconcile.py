"""Part B, Task 4: recompute five SQL answers in pandas and q07 in DuckDB, and time q07 and q08 in all three.

Why numbers are compared with abs(a - b) <= 0.01 + 1e-9 and not with a literal 0.01:
SQLite's ROUND rounds a half away from zero, while pandas rounds a half to the even digit, so the two
engines can differ by exactly 0.01 on an exact half (q08, S1861: SQLite -15.63 against pandas -15.62).
In floating point that difference is 0.010000000000001563, which a literal 0.01 tolerance rejects.

Usage: python part_b_reconcile.py  (after build_db.py and run_queries.py)
Writes outputs/subscriber_features.csv, sql_pandas_reconciliation.csv, q01_unpaged_rows.txt,
engine_comparison.csv.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def named_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def frames_match(a, b):
    """Same shape, same columns; numbers within TOL, everything else equal."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.astype(float).to_numpy(), y.astype(float).to_numpy()
            if not np.all(np.isclose(xv, yv, atol=TOL, rtol=0, equal_nan=True)):
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ------------------------------------------------------------ pandas versions
def pd_q02(subs, plans):
    m = subs.merge(plans, on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = (100 * g["churned"] / g["subscribers"]).round(2)
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(subs, plans):
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return g.sort_values("plan_id")


def pd_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(subs):
    df = subs[["city", "subscriber_id", "monthly_charges_inr"]].sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    df["row_num"] = df.groupby("city").cumcount() + 1
    grp = df.groupby("city")["monthly_charges_inr"]
    df["rnk"] = grp.rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = grp.rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = grp.transform("mean").round(2)
    return df[df["row_num"] <= 3].sort_values(["city", "row_num"])


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = g.shift(1)
    u["usage_3m_avg_gb"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True).round(2)
    u = u[u["month"] == "2026-10"].copy()
    u["usage_change_pct"] = (100 * (u["data_gb"] - u["usage_sep_gb"]) / u["usage_sep_gb"]).round(2)
    u = u.rename(columns={"data_gb": "usage_oct_gb"})
    return u[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]


DUCK_Q07 = """
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr FROM (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subs)
WHERE row_num <= 3 ORDER BY city, row_num
"""

DUCK_Q08 = """
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM (SELECT subscriber_id, month, data_gb,
             LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
             AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                                ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
      FROM usage)
WHERE month = '2026-10' ORDER BY subscriber_id
"""


def timed(fn, repeats=5):
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return round(best, 6)


def main():
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    con = connect()
    q = named_queries()
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    duck = duckdb.connect()                 # DuckDB reads the pandas DataFrames directly
    duck.register("subs", subs)
    duck.register("usage", usage)

    def sql(name):
        return pd.read_sql_query(q[name], con)

    checks = [
        ("q02", "pandas", sql("q02_plan_summary"), pd_q02(subs, plans)),
        ("q03", "pandas", sql("q03_plan_leftjoin"), pd_q03(subs, plans)),
        ("q05", "pandas", sql("q05_set_operations"), pd_q05(tickets)),
        ("q07", "pandas", sql("q07_top_per_city"), pd_q07(subs)),
        ("q08", "pandas", sql("q08_usage_trend"), pd_q08(usage)),
        ("q07", "duckdb", sql("q07_top_per_city"), duck.sql(DUCK_Q07).df()),
    ]
    rec = [(name, eng, len(a), len(b), frames_match(a, b)) for name, eng, a, b in checks]
    pd.DataFrame(rec, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", q["q01_filter"], flags=re.I)
    n_unpaged = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)

    timings = [
        ("sqlite", "q07", timed(lambda: con.execute(q["q07_top_per_city"]).fetchall())),
        ("pandas", "q07", timed(lambda: pd_q07(subs))),
        ("duckdb", "q07", timed(lambda: duck.sql(DUCK_Q07).fetchall())),
        ("sqlite", "q08", timed(lambda: con.execute(q["q08_usage_trend"]).fetchall())),
        ("pandas", "q08", timed(lambda: pd_q08(usage))),
        ("duckdb", "q08", timed(lambda: duck.sql(DUCK_Q08).fetchall())),
    ]
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()
    print(pd.DataFrame(rec, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_string(index=False))
    print("q01 without LIMIT/OFFSET:", n_unpaged)


if __name__ == "__main__":
    main()
