"""Part A, Task 4: a small record validator. It reports problems and never fixes them."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_TOKENS = {"", "NA", "null", "None"}


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and value != value:      # NaN
        return True
    return str(value).strip() in MISSING_TOKENS


def safe_int(value):
    """int(value) or None. "30.0" is not an integer and returns None (it breaks rule type)."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs that the record breaks. Values are checked as given."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                                       # nothing more to check on a missing value
        kind = rules.get("type", "str")
        if kind == "int":
            converted = safe_int(value)
        elif kind == "float":
            converted = safe_float(value)
        else:
            converted = value
        if converted is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and converted < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and converted > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and converted not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
