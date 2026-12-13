"""Part E1: validated ticket extraction with retries and feedback.

Usage: python part_e_extract.py
Writes outputs/extraction_tradeoff.csv, extraction_results.csv, prompt_cleaning.json, extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

SAMPLE_SIZE = 300
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Return a dict with status, attempts, failure_reason, result, prompt_chars."""
    feedback = ""
    prompt_chars = 0
    reason = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as err:
            reason = "parse"
            feedback = ("Your previous response was invalid: it could not be parsed as a JSON object (%s). "
                        "Reply with the JSON object only, with no code fence and no other text." % str(err).split(":")[0])
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": prompt_chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": prompt_chars}


def load_sample():
    t = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(SAMPLE_SIZE).reset_index(drop=True)
    return t


def main():
    os.makedirs("outputs", exist_ok=True)
    sample = load_sample()
    texts = sample["text"].map(clean_for_prompt)

    before, after = int(sample["text"].str.len().sum()), int(texts.str.len().sum())
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    tradeoff = []
    for max_attempts in (1, 2, 3):
        runs = [extract(tid, txt, max_attempts) for tid, txt in zip(sample["ticket_id"], texts)]
        accepted = sum(r["status"] == "accepted" for r in runs)
        calls = sum(r["attempts"] for r in runs)                 # a rejected ticket used max_attempts calls
        tradeoff.append({"max_attempts": max_attempts, "accepted": accepted, "rejected": len(runs) - accepted,
                         "mean_attempts": round(calls / len(runs), 4),
                         "prompt_chars": sum(r["prompt_chars"] for r in runs)})
        if max_attempts == 2:
            rows = []
            for tid, r in zip(sample["ticket_id"], runs):
                res = r["result"] or {}
                rows.append({"ticket_id": tid, "status": r["status"], "attempts": r["attempts"],
                             "failure_reason": r["failure_reason"], "issue_type": res.get("issue_type", ""),
                             "urgency": res.get("urgency", "")})
            results = pd.DataFrame(rows)
            results.to_csv("outputs/extraction_results.csv", index=False)

    pd.DataFrame(tradeoff).to_csv("outputs/extraction_tradeoff.csv", index=False)

    acc = results[results["status"] == "accepted"].merge(sample[["ticket_id", "category"]], on="ticket_id")
    agree = (acc["issue_type"] == acc["category"].map(CATEGORY_TO_ISSUE)).mean()
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": int(len(acc)), "issue_type_agreement": round(float(agree), 4)}, f, indent=2)
    print(pd.DataFrame(tradeoff).to_string(index=False))


if __name__ == "__main__":
    main()
