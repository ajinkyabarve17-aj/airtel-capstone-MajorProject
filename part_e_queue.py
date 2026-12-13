"""Part E5: two priority queues of 25 tickets, urgency only against risk aware.

Usage: python part_e_queue.py  (after part_e_extract.py and part_d_model.py)
Writes outputs/priority_queue.csv and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def churn_rate(queue, churn):
    subs = queue["subscriber_id"].unique()
    return float(churn.loc[subs].mean()), len(subs)


def main():
    os.makedirs("outputs", exist_ok=True)
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    churn = features.set_index("subscriber_id")["churned"]

    df = (ext.merge(tickets, on="ticket_id", how="inner")
             .merge(scores, on="subscriber_id", how="inner"))
    df["u"] = df["urgency"].map(URGENCY_ORDER)
    df["b"] = df["risk_band"].map(BAND_ORDER)

    # sort on the whole key tuple; ticket_id is unique, so no tie remains
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = float(churn.mean())
    u_rate, u_n = churn_rate(urgency_only, churn)
    r_rate, r_n = churn_rate(risk_aware, churn)
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": u_n,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_n,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
