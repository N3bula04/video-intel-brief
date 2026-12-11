"""Who, what, when, where and why: a structured intel summary and a STIX 2.1 export.

Who, what, when and where come from evidence in the brief, each with the
timestamped line it came from. Why (intent) is different: it is an inference
about what the video seems to be trying to do. It is always labelled as an
assessment, with a confidence level, the lines behind it and the other
readings that were considered, and never stated as fact.

Everything here is rule-based and local. It reads the finished brief, so it
can also be run again on an older brief.json with ``vib export``.
"""
import json
import re
import uuid
from datetime import datetime, timezone

from .claims import claim_rows, timestamp

ASSESSMENT_LABEL = "Assessment (inferred from wording, not fact)"
INTENT_CAVEAT = ("This reading comes from keyword cues in the transcript. It cannot see tone, "
                 "editing or context, so it is capped at moderate confidence. Treat it as a "
                 "starting hypothesis to test, not a conclusion.")
# STIX 2.1 Appendix A maps the words low / moderate / high to 15 / 50 / 85.
STIX_CONFIDENCE = {"low": 15, "moderate": 50, "high": 85}
# The namespace STIX 2.1 gives for deterministic cyber-observable identifiers.
SCO_NAMESPACE = uuid.UUID("00abedb4-aa42-466c-9c01-fed23315a9b7")

MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
ORDINAL = (r"(?:\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
           r"tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
           r"eighteenth|nineteenth|twentieth|(?:twenty|thirty)-?(?:first|second|third|fourth|fifth|"
           r"sixth|seventh|eighth|ninth)?|thirtieth)")
WHEN = re.compile(
    rf"\b(?:(?:the\s+)?{ORDINAL}\s+of\s+{MONTH}|{MONTH}\s+{ORDINAL}(?:,?\s+\d{{4}})?|{MONTH}\s+\d{{4}}"
    rf"|{ORDINAL}\s+{MONTH}(?:\s+\d{{4}})?|{MONTH}"
    r"|(?:next|last|this)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|week|month|year|morning|evening)"
    r"|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|today|tonight|yesterday|tomorrow"
    r"|\d{1,2}(?::\d{2})?\s?(?:a\.?m\.?|p\.?m\.?)|(?:19|20)\d{2})\b",
    re.I,
)
ORG_WORDS = re.compile(
    r"\b(?:Authority|Ministry|Department|Agency|Police|Council|Commission|Committee|Office|Bureau|"
    r"Company|Corporation|Corp|Inc|Ltd|Bank|University|College|School|Hospital|Party|Group|"
    r"Association|Union|Federation|Foundation|Institute|Army|Navy|Force|Forces|Court|Parliament|"
    r"Government|Embassy|Board|Service|Services|News|Times|Post|Network|Club)\b"
)
NAME = r"[A-Z][\w’'-]*(?:[ \t]+(?:of[ \t]+|de[ \t]+)?[A-Z][\w’'-]*)*"
PLACE_CUE = re.compile(rf"\b(?:in|at|from|near|outside|inside|across)[ \t]+(?:the[ \t]+)?({NAME})")
NOT_PLACES = {
    "I", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "English", "Mandarin", "Malay", "Chinese",
}

# Each reading of intent and the wording that suggests it. One line counts once per reading.
INTENTS = [
    ("to inform or report", re.compile(
        r"\b(?:reporting|reported|according to|officials? (?:say|said)|(?:says|said|confirmed|announced) "
        r"(?:that|the|it|on)|breaking|here(?:'s| is) what we know|investigators?|inspectors?)\b", re.I)),
    ("to announce a plan or change", re.compile(
        r"\b(?:will (?:be|reopen|open|start|begin|close|launch)|starting (?:from|on)|from (?:Monday|Tuesday|"
        r"Wednesday|Thursday|Friday|Saturday|Sunday|next)|(?:are|is) adding|plans? to|launch(?:es|ing)?|"
        r"scheduled|reopen)\b", re.I)),
    ("to persuade or advocate", re.compile(
        r"\b(?:we must|we need to|you should|we should|it(?:'s| is) time to|i believe|i think|unacceptable|"
        r"wrong|stand up|fight for|have to)\b", re.I)),
    ("to mobilise people to act", re.compile(
        r"\b(?:join us|join the|sign (?:up|the)|vote for|share this|come (?:down|to)|protest|rally|donate|"
        r"contact your|tell your|take action)\b", re.I)),
    ("to promote or sell", re.compile(
        r"\b(?:buy|discount|promo code|on sale|order now|link in|sponsored|free trial|limited offer|"
        r"price is)\b", re.I)),
    ("to warn or alarm", re.compile(
        r"\b(?:warning|warn|danger(?:ous)?|beware|threat|scam|urgent|avoid|stay away|at risk)\b", re.I)),
    ("to explain or teach", re.compile(
        r"\b(?:how to|step (?:one|two|\d)|here(?:'s| is) how|tutorial|let me (?:show|explain)|"
        r"in this video)\b", re.I)),
]


def _english(line) -> str:
    return " ".join((line.get("english") or line.get("text") or "").split())


def _evidence(line, text=None) -> dict:
    return {"time": timestamp(line["start"]), "seconds": round(float(line["start"]), 2),
            "speaker": line.get("speaker"), "quote": text or _english(line)}


def _first_mention(transcript, phrase):
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.I)
    for line in transcript:
        if pattern.search(_english(line)):
            return _evidence(line)
    return None


def _names(brief):
    return [row for row in brief.get("names", []) if row.get("status") == "assigned"]


def _who(brief):
    transcript = brief.get("transcript", [])
    cards = {card["speaker"]: card for card in brief.get("cards", [])}
    people, named_speakers, named = [], set(), set()
    for row in _names(brief):
        card = cards.get(row.get("speaker")) or {}
        evidence = row.get("evidence") or {}
        people.append({
            "name": row["name"], "speaker": row.get("speaker"),
            "role": card.get("role") or card.get("assessment"),
            "name_source": row.get("source"), "confidence": row.get("confidence"),
            "evidence": {"time": timestamp(evidence.get("timestamp") or 0),
                         "quote": evidence.get("translation") or evidence.get("quote") or evidence.get("text")},
        })
        named_speakers.add(row.get("speaker"))
        named.add(row["name"].casefold())
    for row in brief.get("named_on_screen", []):
        if row["name"].casefold() in named:
            continue
        people.append({
            "name": row["name"], "speaker": None, "role": row.get("role"),
            "name_source": "caption card only", "confidence": None,
            "evidence": {"time": timestamp(row["first_seen"]), "quote": row.get("caption")},
        })
        named.add(row["name"].casefold())
    unnamed = [
        {"speaker": card["speaker"], "role": card.get("role") or card.get("assessment"),
         "speaking_share": round(card.get("speaking_share") or 0.0, 3)}
        for card in brief.get("cards", []) if card["speaker"] not in named_speakers
    ]
    entities = brief.get("entities") or (brief.get("summary") or {}).get("entities") or {}
    candidates = list(entities.get("Organisations", []))
    candidates += [value for value in entities.get("Other", []) if ORG_WORDS.search(value)]
    organisations = []
    for value in dict.fromkeys(candidates):
        if value.casefold() in named:
            continue
        organisations.append({"name": value, "first_mention": _first_mention(transcript, value)})
    return {"people": people, "unnamed_speakers": unnamed, "organisations": organisations}


def _what(brief):
    summary = brief.get("summary") or {}
    return {
        "topic": brief.get("topic", summary.get("topic")),
        "summary": brief.get("about", summary.get("about")),
        "key_points": [{"time": timestamp(point["start"]), "text": point["text"]}
                       for point in summary.get("key_points", [])],
        "claims_to_verify": len(claim_rows(brief)),
    }


def _when(brief):
    mentioned, seen = [], set()
    for line in brief.get("transcript", []):
        for match in WHEN.finditer(_english(line)):
            phrase = " ".join(match.group().split())
            if phrase.casefold() == "may" or (phrase.casefold(), line["start"]) in seen:
                continue
            seen.add((phrase.casefold(), line["start"]))
            mentioned.append({"phrase": phrase, **_evidence(line)})
    provenance = brief.get("provenance") or {}
    tags = provenance.get("container_tags") or {}
    return {
        "mentioned": mentioned,
        "file_says_created": tags.get("creation_time"),
        "collected_at": provenance.get("collected_at"),
        "analysed_at": provenance.get("analysed_at"),
        "note": ("Dates mentioned are what speakers said, relative to when they spoke. "
                 "The file's own creation time is what the file claims and can be edited."),
    }


def _where(brief):
    transcript = brief.get("transcript", [])
    people = {row["name"].casefold() for row in _names(brief)}
    entities = brief.get("entities") or (brief.get("summary") or {}).get("entities") or {}
    places = {}
    for value in entities.get("Places", []):
        places[value.casefold()] = {"name": value, "basis": "place name (named-entity model)",
                                    "first_mention": _first_mention(transcript, value)}
    for line in transcript:
        for match in PLACE_CUE.finditer(_english(line)):
            value = match.group(1)
            key = value.casefold()
            if (key in places or key in people or value in NOT_PLACES or ORG_WORDS.search(value)
                    or len(value) < 3):
                continue
            places[key] = {"name": value, "basis": "wording such as 'in', 'at' or 'from' (possible place)",
                           "first_mention": _evidence(line)}
    return {"places": list(places.values()),
            "note": "Places are only what the video mentions. Nothing here locates where it was filmed."}


def _why(brief):
    transcript = brief.get("transcript", [])
    hits = {label: [] for label, _ in INTENTS}
    for line in transcript:
        text = _english(line)
        for label, pattern in INTENTS:
            if pattern.search(text):
                hits[label].append(line)
    ranked = sorted(hits.items(), key=lambda item: -len(item[1]))
    top, lines = ranked[0]
    if not lines:
        return {"label": ASSESSMENT_LABEL, "assessment": None, "confidence": None,
                "basis": "No wording in the transcript pointed to a purpose, so intent was not assessed.",
                "evidence": [], "alternatives": [], "caveat": INTENT_CAVEAT}
    runner_up = len(ranked[1][1])
    confidence = "moderate" if len(lines) >= 4 and len(lines) >= 2 * max(runner_up, 1) else "low"
    basis = (f"{len(lines)} of {len(transcript)} lines use wording that fits this reading"
             + (f"; the next reading has {runner_up}." if runner_up else "; no other reading had support."))
    return {
        "label": ASSESSMENT_LABEL,
        "assessment": f"The video's apparent aim is {top}.",
        "confidence": confidence,
        "basis": basis,
        "evidence": [_evidence(line) for line in lines[:3]],
        "alternatives": [{"reading": label, "lines": len(found)} for label, found in ranked[1:] if found],
        "caveat": INTENT_CAVEAT,
    }


def five_ws(brief: dict) -> dict:
    """Return the who / what / when / where / why summary for a finished brief."""
    return {"who": _who(brief), "what": _what(brief), "when": _when(brief),
            "where": _where(brief), "why": _why(brief)}


def five_ws_lines(intel: dict) -> list[tuple[str, list[str]]]:
    """Plain-text lines for each heading, shared by the HTML and Markdown reports."""
    who = intel["who"]
    who_lines = [
        f'{row["name"]} ({row["speaker"] or "not linked to a voice"}'
        f'{", " + row["role"].rstrip(".") if row.get("role") else ""}), '
        f'named by {row["name_source"]} at {row["evidence"]["time"]}'
        for row in who["people"]
    ]
    who_lines += [f'{row["speaker"]}, unnamed ({row["speaking_share"]:.0%} of speaking time)'
                  for row in who["unnamed_speakers"]]
    who_lines += [f'Organisation: {row["name"]}' + (f' (first at {row["first_mention"]["time"]})'
                                                    if row["first_mention"] else "")
                  for row in who["organisations"]]
    what = intel["what"]
    what_lines = [f'Topic: {what["topic"]}'] if what["topic"] else []
    what_lines += [f'{point["time"]} {point["text"]}' for point in what["key_points"][:5]]
    if what["claims_to_verify"]:
        what_lines.append(f'{what["claims_to_verify"]} claims to verify in claims.csv')
    when = intel["when"]
    when_lines = [f'"{row["phrase"]}" said at {row["time"]}' for row in when["mentioned"][:8]]
    if when["file_says_created"]:
        when_lines.append(f'File says it was created {when["file_says_created"]} (unverified)')
    if when["collected_at"]:
        when_lines.append(f'Collected {when["collected_at"]}')
    where_lines = [
        f'{row["name"]}' + (f' (at {row["first_mention"]["time"]})' if row["first_mention"] else "")
        + ("" if row["basis"].startswith("place name") else ", possible place")
        for row in intel["where"]["places"]
    ]
    why = intel["why"]
    if why["assessment"]:
        why_lines = [f'{why["label"]}: {why["assessment"]} Confidence: {why["confidence"]}. {why["basis"]}']
        why_lines += [f'{row["time"]} {row["speaker"] or ""}: "{row["quote"]}"'.replace(" :", ":")
                      for row in why["evidence"]]
        if why["alternatives"]:
            why_lines.append("Also considered: " + ", ".join(
                f'{row["reading"]} ({row["lines"]} lines)' for row in why["alternatives"]))
        why_lines.append(why["caveat"])
    else:
        why_lines = [why["basis"]]
    return [("Who", who_lines), ("What", what_lines), ("When", when_lines),
            ("Where", where_lines), ("Why (intent)", why_lines)]


def _stix_time(value=None) -> str:
    if value:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        parsed = datetime.now(timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _sco_id(kind, contributing):
    canonical = json.dumps(contributing, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return f"{kind}--{uuid.uuid5(SCO_NAMESPACE, canonical)}"


def _sdo(kind, created, **properties):
    return {"type": kind, "spec_version": "2.1", "id": f"{kind}--{uuid.uuid4()}",
            "created": created, "modified": created, **properties}


def stix_bundle(brief: dict, intel: dict | None = None) -> dict:
    """Build a STIX 2.1 bundle for threat intel platforms such as OpenCTI or MISP.

    The bundle holds a report, the analysed file (and its URL) as observed data,
    an identity for each named person and organisation, and two notes: the
    who/what/when/where summary and the labelled intent assessment. Places stay
    in the note, because a STIX location needs a country, region or coordinates
    and the video gives only a name.
    """
    intel = intel or five_ws(brief)
    provenance = brief.get("provenance") or {}
    source = brief.get("source") or {}
    created = _stix_time(provenance.get("analysed_at"))
    tool = _sdo("identity", created, name="Video Intel Brief (vib)", identity_class="system",
                description="Local, rule-based video analysis. Output is leads to verify, not findings.")
    author = {"created_by_ref": tool["id"]}
    observables = []
    if provenance.get("sha256"):
        hashes = {"SHA-256": provenance["sha256"]}
        file_object = {"type": "file", "spec_version": "2.1",
                       "id": _sco_id("file", {"hashes": hashes, "name": provenance.get("file_name")}),
                       "hashes": hashes}
        if provenance.get("file_name"):
            file_object["name"] = provenance["file_name"]
        if provenance.get("size_bytes"):
            file_object["size"] = int(provenance["size_bytes"])
        observables.append(file_object)
    if source.get("url"):
        observables.append({"type": "url", "spec_version": "2.1",
                            "id": _sco_id("url", {"value": source["url"]}), "value": source["url"]})
    objects = [tool, *observables]
    if observables:
        seen_at = _stix_time(provenance.get("collected_at") or provenance.get("analysed_at"))
        objects.append(_sdo("observed-data", created, **author, first_observed=seen_at,
                            last_observed=seen_at, number_observed=1,
                            object_refs=[item["id"] for item in observables]))
    for person in intel["who"]["people"]:
        description = (f'Named by {person["name_source"]} at {person["evidence"]["time"]}: '
                       f'"{person["evidence"]["quote"]}". Not verified outside the video.')
        properties = {"name": person["name"], "identity_class": "individual", "description": description}
        if person.get("role"):
            properties["roles"] = [person["role"].rstrip(".")]
        if person.get("confidence") is not None:
            properties["confidence"] = max(0, min(100, round(float(person["confidence"]) * 100)))
        objects.append(_sdo("identity", created, **author, **properties))
    for organisation in intel["who"]["organisations"]:
        objects.append(_sdo("identity", created, **author, name=organisation["name"],
                            identity_class="organization",
                            description="Mentioned in the video. Not verified outside the video."))
    report_refs = [item["id"] for item in objects if item is not tool]
    summary_text = "\n".join(
        f"{heading}:\n" + ("\n".join(f"- {line}" for line in lines) or "- (nothing found)")
        for heading, lines in five_ws_lines(intel) if heading != "Why (intent)"
    )
    title = source.get("title") or provenance.get("file_name") or "Video brief"
    report = _sdo("report", created, **author, name=f"Video brief: {title}",
                  description=intel["what"]["summary"] or "Video brief.",
                  published=created, report_types=["observed-data"], object_refs=report_refs or [tool["id"]])
    notes = [_sdo("note", created, **author, abstract="Who, what, when, where", content=summary_text,
                  object_refs=[report["id"]])]
    why = intel["why"]
    if why["assessment"]:
        evidence = "\n".join(f'- {row["time"]} {row["speaker"] or ""}: "{row["quote"]}"' for row in why["evidence"])
        notes.append(_sdo("note", created, **author, abstract=f'{why["label"]}: intent',
                          content=f'{why["assessment"]} {why["basis"]}\n{evidence}\n{why["caveat"]}',
                          confidence=STIX_CONFIDENCE[why["confidence"]],
                          labels=["assessment", "inferred"], object_refs=[report["id"]]))
    return {"type": "bundle", "id": f"bundle--{uuid.uuid4()}", "objects": [*objects, report, *notes]}
