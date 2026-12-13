"""Part A, Tasks 3, 4, 5 and 6: audit the raw subscriber export, validate it, clean all three sources
and measure what the imputation choice costs.

Usage: python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and, under outputs/: audit_report.csv,
validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv.
"""
import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

RAW = "data/raw_subscribers.csv"
CLEAN_DIR = "data/clean"
MISSING = {"", "NA", "null", "None"}
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
            "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
            "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
            "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw():
    return pd.read_csv(RAW, dtype=str, keep_default_na=False)


def plan_ids():
    return set(pd.read_csv("data/plans.csv", dtype=str)["plan_id"])


def missing_mask(s):
    return s.str.strip().isin(MISSING)


# ---------------------------------------------------------------- Task 3: audit
def audit(raw, known_plans):
    tenure = pd.to_numeric(raw["tenure_months"].where(~missing_mask(raw["tenure_months"])), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].where(~missing_mask(raw["monthly_charges_inr"])), errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    tenure_ok = tenure.between(1, 72)
    charges_ok = charges > 0
    comparable = tenure_ok & charges_ok
    no_exact = raw.drop_duplicates(keep="first")
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", int(no_exact["subscriber_id"].duplicated(keep="first").sum())),
        ("missing_tenure_months", int(missing_mask(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(missing_mask(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(missing_mask(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(missing_mask(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure_ok).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~charges_ok).sum())),
        ("billing_total_mismatch", int((comparable & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int(((plan != "") & ~plan.isin(known_plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- Task 4: validation report
def validation_rows(df, stage):
    counts, bad_rows = {}, 0
    for rec in df.to_dict("records"):
        problems = validate_record(rec, SCHEMA)
        if problems:
            bad_rows += 1
        for p in problems:
            counts[p] = counts.get(p, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ---------------------------------------------------------------- Task 5: cleaning rules, in order
def r1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def r2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c == "cancellation_reason":
            continue
        df[c] = df[c].where(~df[c].isin(MISSING), np.nan)
    return df


def r3_standardise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda p: re.sub(r"\D", "", p)[-10:] if isinstance(p, str) else p)
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def r4_dedupe(df):
    n0 = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    exact = n0 - len(df)
    df["_pos"] = np.arange(len(df))
    df["_lu"] = pd.to_datetime(df["last_updated"], errors="coerce")
    # latest last_updated wins; on a tie the row later in the file wins
    df = df.sort_values(["subscriber_id", "_lu", "_pos"]).drop_duplicates("subscriber_id", keep="last")
    stale = n0 - exact - len(df)
    df = df.sort_values("_pos").drop(columns=["_pos", "_lu"]).reset_index(drop=True)
    return df, exact, stale


def r5_reject_plans(df, known_plans):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(known_plans)
    rejected = pd.concat([
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[missing, "subscriber_id"], "reason": "missing_plan_id"}),
        pd.DataFrame({"entity": "subscriber", "record_id": df.loc[unknown, "subscriber_id"], "reason": "unknown_plan_id"}),
    ], ignore_index=True)
    return df[~missing & ~unknown].reset_index(drop=True), rejected


def r6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()                       # missing in the raw file
    bad_tenure = ~df["tenure_months"].between(1, 72) & df["tenure_months"].notna()
    bad_charge = (df["monthly_charges_inr"] <= 0) & df["monthly_charges_inr"].notna()
    df.loc[bad_tenure, "tenure_months"] = np.nan
    df.loc[bad_charge, "monthly_charges_inr"] = np.nan
    df["tenure_months_imputed"] |= bad_tenure                   # made missing by this step
    df["monthly_charges_inr_imputed"] |= bad_charge
    return df


def r7_impute(df):
    df = df.copy()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def r8_dates(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def r9_billing(df):
    df = df.copy()
    usable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = usable & (df["total_billed_inr"] != expected)
    return df


def r10_finish(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(float)
    return df[OUT_COLS]


def clean_subscribers(raw, known_plans):
    df = r1_trim(raw)
    df = r2_missing(df)
    df = r3_standardise(df)
    df, exact, stale = r4_dedupe(df)
    df, rejected = r5_reject_plans(df, known_plans)
    df = r6_numeric(df)
    df = r7_impute(df)
    df = r8_dates(df)
    df = r9_billing(df)
    df = r10_finish(df)
    return df, rejected, {"exact": exact, "stale": stale}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_subscriber_cleaning(known_plans):
    """One full, independent run: read the raw file, clean it, write it, hash it."""
    clean, rejected, dup = clean_subscribers(read_raw(), known_plans)
    path = os.path.join(CLEAN_DIR, "subscribers.csv")
    clean.to_csv(path, index=False)
    return clean, rejected, dup, sha256(path)


# ---------------------------------------------------------------- tickets and usage
def clean_tickets(valid_ids):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(rows)
    orphan = ~t["subscriber_id"].isin(valid_ids)
    rejected = pd.DataFrame({"entity": "ticket", "record_id": t.loc[orphan, "ticket_id"], "reason": "orphan_subscriber"})
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    cols = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city",
            "agent_id", "resolution_hours", "text"]
    return t[cols], rejected


def clean_usage(valid_ids):
    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan = ~u["subscriber_id"].isin(valid_ids)
    rejected = pd.DataFrame({"entity": "monthly_usage",
                             "record_id": u.loc[orphan, "subscriber_id"] + "|" + u.loc[orphan, "month"],
                             "reason": "orphan_subscriber"})
    return u[~orphan].reset_index(drop=True), rejected


# ---------------------------------------------------------------- Task 6: imputation experiment
def imputation_experiment(clean):
    known = clean[~clean["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    n = len(known)
    rng = random.Random(7)
    hidden = rng.sample(range(n), 200)
    mask = np.zeros(n, dtype=bool)
    mask[hidden] = True
    rest, test = known[~mask], known[mask]
    truth = test["monthly_charges_inr"].to_numpy()
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": np.full(len(test), rest["monthly_charges_inr"].mean()),
        "global_median": np.full(len(test), rest["monthly_charges_inr"].median()),
        "plan_median": test["plan_id"].map(plan_med).to_numpy(),
    }
    return pd.DataFrame([(k, round(float(np.mean(np.abs(v - truth))), 2)) for k, v in guesses.items()],
                        columns=["strategy", "mae_inr"])


def main():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs(CLEAN_DIR, exist_ok=True)
    known_plans = plan_ids()
    raw = read_raw()

    audit(raw, known_plans).to_csv("outputs/audit_report.csv", index=False)

    clean, rej_subs, dup, hash1 = run_subscriber_cleaning(known_plans)
    _, _, _, hash2 = run_subscriber_cleaning(known_plans)          # second full run: must be identical

    clean_as_text = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), dtype=str, keep_default_na=False)
    vrows = validation_rows(raw, "raw") + validation_rows(clean_as_text, "clean")
    pd.DataFrame(vrows, columns=["stage", "field", "rule", "violations"]).to_csv(
        "outputs/validation_report.csv", index=False)

    valid_ids = set(clean["subscriber_id"])
    tickets, rej_t = clean_tickets(valid_ids)
    tickets.to_csv(os.path.join(CLEAN_DIR, "tickets.csv"), index=False)
    usage, rej_u = clean_usage(valid_ids)
    usage.to_csv(os.path.join(CLEAN_DIR, "monthly_usage.csv"), index=False)

    pd.concat([rej_subs, rej_t, rej_u], ignore_index=True).to_csv("outputs/rejected_rows.csv", index=False)

    log = {
        "exact_duplicates_dropped": dup["exact"],
        "stale_key_duplicates_dropped": dup["stale"],
        "rejected_subscribers": len(rej_subs),
        "imputed_tenure_months": int(clean["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean["signup_date_invalid"].sum()),
        "subscribers_out": len(clean),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rej_t),
        "rejected_usage_rows": len(rej_u),
        "sha256_run1": hash1,
        "sha256_run2": hash2,
    }
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)

    imputation_experiment(clean).to_csv("outputs/imputation_experiment.csv", index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
