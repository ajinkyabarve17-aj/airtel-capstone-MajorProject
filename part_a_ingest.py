"""Part A, Task 2: pull every ticket out of the paginated, rate-limited ticket service.

Usage: python part_a_ingest.py   (writes outputs/ingest_report.json)
The token is read from the environment (CARE_API_TOKEN) with the public demo default; it is never printed.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_CONSECUTIVE_FAILURES = 5


def _auth_headers():
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def _get_page(api, page, per_page, headers, sleep, stats):
    """Fetch one page, retrying 429s and timeouts. Returns the JSON list of that page."""
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            wait = 2 ** failures                     # 1, 2, 4, ... for consecutive failures on this page
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue

        if resp.status_code in (400, 401):
            # a bad request or a bad token will not get better by asking again
            raise RuntimeError("ticket service answered HTTP %d on page %d" % (resp.status_code, page))

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            retry_after = resp.headers.get("Retry-After")   # exact key: the stand-in uses a plain dict
            wait = float(retry_after) if retry_after is not None else 2 ** failures
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("page %d failed %d times in a row" % (page, failures))
            stats["simulated_wait_seconds"] += wait
            sleep(wait)
            continue

        if not resp.ok:
            raise RuntimeError("ticket service answered HTTP %d on page %d" % (resp.status_code, page))
        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch every page until the first empty page; drop repeated ticket_id values (keep the first).

    Returns (rows, stats)."""
    stats = {"raw_rows_fetched": 0, "unique_tickets": 0, "duplicates_removed": 0, "api_calls": 0,
             "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    headers = _auth_headers()
    fetched = []
    page = 1
    while True:
        rows = _get_page(api, page, per_page, headers, sleep, stats)
        if not rows:
            break
        stats["pages_with_data"] += 1
        fetched.extend(rows)
        page += 1

    seen, unique = set(), []
    for r in fetched:
        if r["ticket_id"] in seen:
            continue
        seen.add(r["ticket_id"])
        unique.append(r)

    stats["raw_rows_fetched"] = len(fetched)
    stats["unique_tickets"] = len(unique)
    stats["duplicates_removed"] = len(fetched) - len(unique)
    return unique, stats


def auth_failure_check():
    """Call a fresh service once without the Authorization header, through the same error handling."""
    api = MockTicketAPI()
    stats = {"api_calls": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    status = None
    try:
        _get_page(api, 1, 50, {}, lambda s: None, stats)
    except RuntimeError as err:
        status = int(str(err).split("HTTP ")[1].split()[0])
    retried = api.calls > 1
    return status, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    status, retried = auth_failure_check()
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(stats["simulated_wait_seconds"]),
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
