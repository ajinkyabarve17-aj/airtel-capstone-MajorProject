"""Part B, Tasks 1 and 2: build data/care.db from Part A's clean files and prove the constraints work.

Usage: python build_db.py   (writes outputs/db_counts.csv and outputs/constraint_tests.csv)
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")       # on every connection, or foreign keys are ignored
    return con


def load(con):
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    subs = subs[["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
                 "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date",
                 "cancellation_reason", "retention_offer_declined", "churned"]].copy()   # bookkeeping columns stay out
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    subs["signup_date"] = subs["signup_date"].replace("", None)
    subs["cancellation_reason"] = subs["cancellation_reason"].replace("", None)
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    # parents first, so every foreign key already has its row
    for name, df in [("plans", plans), ("agents", agents), ("subscribers", subs),
                     ("tickets", tickets), ("monthly_usage", usage)]:
        df = df.astype(object).where(df.notna(), None)
        cols = list(df.columns)
        sql = "INSERT INTO %s (%s) VALUES (%s)" % (name, ", ".join(cols), ", ".join("?" * len(cols)))
        con.executemany(sql, df.itertuples(index=False, name=None))
    con.commit()


def counts(con):
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in tables],
                        columns=["table", "rows"])


SUB_COLS = ("subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, "
            "support_calls_30d, autopay, retention_offer_declined, churned")


def sub_values(sid="S9001", name="Test Person", phone="9000000001", plan="P01", calls=0):
    return (sid, name, phone, "Delhi", plan, "month-to-month", 12, 299.0, calls, 1, 0, 0)


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()[0]
    ins_sub = "INSERT INTO subscribers (%s) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)" % SUB_COLS
    ins_ticket = ("INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, "
                  "agent_id, resolution_hours, text) VALUES (?,?,?,?,?,?,?,?,?,?)")
    tests = [
        ("fk_unknown_plan", ins_sub, sub_values(plan="P99")),
        ("pk_duplicate", ins_sub, sub_values(sid="S0001", phone="9000000002")),
        ("unique_phone", ins_sub, sub_values(phone=existing_phone)),
        ("not_null_name", ins_sub, sub_values(name=None)),
        ("fk_unknown_subscriber", ins_ticket,
         ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", None, "test")),
    ]
    rows = []
    for name, sql, values in tests:
        try:
            con.execute(sql, values)
            rows.append((name, False, "insert succeeded"))
        except sqlite3.IntegrityError as err:
            rows.append((name, True, str(err)))
        con.rollback()

    # defaults: leave country and support_calls_30d out and read back what SQLite filled in
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9002', 'Default Test', '9000000003', 'Pune', 'P01', 'one-year', 10, 299.0, 0, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9002'").fetchone()
    con.rollback()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    load(con)
    constraint_tests(con).to_csv("outputs/constraint_tests.csv", index=False)
    c = counts(con)                        # counted after the tests: the rollbacks leave them unchanged
    c.to_csv("outputs/db_counts.csv", index=False)
    con.close()
    print(c.to_string(index=False))


if __name__ == "__main__":
    main()
