"""Export each speaker's notable claims as a verification worksheet (claims.csv).

Every claim starts as "unverified". The worksheet gives the analyst the exact
quote, when it was said and by whom, why the tool flagged it, and a suggested
first check, with empty columns for the result and notes. It is a list of
leads to check, not a finding.
"""
import csv
import io
import re


HEADERS = ["claim_id", "time", "seconds", "speaker", "speaker_name", "quote", "flagged_as",
           "suggested_check", "status", "verified_by", "analyst_notes", "source_url", "source_sha256"]
NUMBER_WORDS = (r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|"
                r"fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|billion|percent|per cent|half)\b")
FIGURE = re.compile(rf"\d|{NUMBER_WORDS}", re.I)
DATE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|yesterday|tomorrow|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"last (?:week|month|year)|next (?:week|month|year))\b", re.I)
FIRST_HAND = re.compile(r"\b(?:i|we)\s+(?:saw|found|have|am|are|was|were|know|remember)\b", re.I)
OPINION = re.compile(r"\b(?:i|we)\s+(?:think|believe|feel|argue|recommend|claim)\b", re.I)
ABSOLUTE = re.compile(r"\b(?:always|never)\b", re.I)
CHECKS = [
    ("figure", FIGURE, "Check the number against an official or primary source."),
    ("date or schedule", DATE, "Confirm the date with an official notice or a second source."),
    ("first-hand account", FIRST_HAND, "Look for independent confirmation: another witness, a record or imagery."),
    ("opinion", OPINION, "Treat as the speaker's view; note who holds it and why."),
    ("absolute statement", ABSOLUTE, "Look for counter-examples before relying on it."),
]
FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def timestamp(seconds: float) -> str:
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _cell(value):
    """Stop a spreadsheet from running a quote that starts like a formula."""
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(FORMULA_START) else text


def classify(text):
    kinds = [(kind, check) for kind, pattern, check in CHECKS if pattern.search(text)]
    if not kinds:
        return "statement", "Find a second, independent source."
    return "; ".join(kind for kind, _ in kinds), " ".join(check for _, check in kinds)


def claim_rows(brief):
    provenance = brief.get("provenance") or {}
    source_url = (brief.get("source") or {}).get("url")
    rows = []
    for card in brief.get("cards", []):
        for claim in card.get("claims", []):
            flagged, check = classify(claim["text"])
            rows.append({
                "seconds": round(float(claim["start"]), 2), "time": timestamp(claim["start"]),
                "speaker": card["speaker"], "speaker_name": card.get("name") or "",
                "quote": claim["text"], "flagged_as": flagged, "suggested_check": check,
                "status": "unverified", "verified_by": "", "analyst_notes": "",
                "source_url": source_url or "", "source_sha256": provenance.get("sha256") or "",
            })
    rows.sort(key=lambda row: (row["seconds"], row["speaker"]))
    for number, row in enumerate(rows, 1):
        row["claim_id"] = f"C{number:03d}"
    return rows


def claims_csv(brief) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=HEADERS, lineterminator="\n")
    writer.writeheader()
    for row in claim_rows(brief):
        writer.writerow({key: _cell(row[key]) for key in HEADERS})
    return output.getvalue()
