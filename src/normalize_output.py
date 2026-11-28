"""Normalize explicitly structured model replies for export."""
import json
import re

from evaluate import parse


FENCE = re.compile(r"```(?:json|text)?[ \t]*\r?\n(.*?)\r?\n```", re.I | re.S)
FIELD = re.compile(r"(emotion|evidence|confidence)\s*[:：]\s*(.+)", re.I)


def normalize(record):
    """Return a status and a validated three-field payload, or None."""
    raw = record.get("raw", "").strip()
    if not raw or record["status"] in {"call_failed", "interrupted"}:
        return record["status"], None
    fence = FENCE.fullmatch(raw)
    body = fence.group(1).strip() if fence else raw
    status, payload = parse(body)
    if status == "valid":
        return ("normalized" if fence else "valid"), payload
    if status != "invalid_json":
        return status, None

    fields = {}
    for line in body.splitlines():
        if not line.strip():
            continue
        match = FIELD.fullmatch(line.strip())
        if not match:
            return "invalid_json", None
        key, value = match.groups()
        key = key.lower()
        if key in fields:
            return "invalid_fields", None
        fields[key] = value.strip()
    if set(fields) != {"emotion", "evidence", "confidence"}:
        return "invalid_fields", None
    number = fields["confidence"]
    if not re.fullmatch(r"(?:0|1)(?:\.\d+)?", number, re.ASCII):
        return "invalid_fields", None
    fields["confidence"] = float(number)
    fields["emotion"] = fields["emotion"].lower()
    status, payload = parse(json.dumps(fields))
    if status == "valid":
        return "normalized", payload
    return status, None
