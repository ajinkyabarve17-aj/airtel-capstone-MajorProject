"""Part E1: one extraction contract, used both to write the prompt and to check the reply.

The allowed values live only in CONTRACT below; the prompt text and the checker are both derived from it.
"""
import json

CONTRACT = {
    "reasoning":        {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name":    {"type": "string", "nullable": True},
    "product":          {"type": "string", "nullable": True},
    "issue_type":       {"type": "string", "nullable": False, "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency":          {"type": "string", "nullable": False, "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr":       {"type": "number", "nullable": True},
}


def clean_for_prompt(text):
    """Drop shouting punctuation and collapse whitespace before the text reaches the model."""
    return " ".join(text.replace("!", "").split())


def contract_text():
    """The contract as the model sees it, serialised from the single definition above."""
    spec = {}
    for key, rule in CONTRACT.items():
        desc = rule["type"] + (" or null" if rule["nullable"] else "")
        if "allowed" in rule:
            desc += ", one of: " + ", ".join(rule["allowed"])
        if "note" in rule:
            desc += " (" + rule["note"] + ")"
        spec[key] = desc
    return json.dumps(spec, indent=2)


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and the customer message as the very last line."""
    parts = ["Write only valid JSON following this contract. Return one JSON object with exactly these keys.",
             contract_text()]
    if feedback:
        parts.append(feedback)
    parts.append("MESSAGE: " + text)
    return "\n".join(parts)


def parse(raw):
    """Strict parse: a JSON object or ValueError. Nothing is repaired (a code fence is a failure)."""
    try:
        obj = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as err:
        raise ValueError("not valid JSON: %s" % err) from None
    if not isinstance(obj, dict):
        raise ValueError("JSON is not an object")
    return obj


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)    # a boolean is not a number
    return False


def check(result):
    """Return the list of problems: missing keys, unexpected keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule["nullable"]:
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s, got %r" % (key, rule["type"], value))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s, got %r" % (key, ", ".join(rule["allowed"]), value))
    for key in result:
        if key not in CONTRACT:
            problems.append("unexpected key %s" % key)
    return problems
