"""Render briefs in HTML, JSON, and Markdown."""
import base64
import json
import os
import re
from html import escape
from pathlib import Path
from time import perf_counter
from statistics import median

from .claims import claim_rows, claims_csv
from .codex_summary import ASSESSMENT
from .fetch import http_url
from .intel import five_ws, five_ws_lines, stix_bundle
from .names import _caption_agrees
from .people import ASSESSMENT_HEADING, identity_role, merge_linked_identities
from .provenance import NOTE as PROVENANCE_NOTE, provenance_rows
from .transcribe import MACHINE_TRANSLATION, language_name

TRANSLATION_NOTE = ("English for lines in other languages is Whisper's machine translation. "
                    "Have a fluent reader check any line you rely on.")
GALLERY_NOTE = "Faces are grouped by visual similarity within this video. Names come from text evidence."

CSP = "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'"
CSS = """
:root { color-scheme: light; font: 16px/1.55 system-ui, sans-serif; color: #172433;
background: #f0f4f7; }
body { margin: 0 auto; padding: 2rem 1rem; max-width: 65rem; }
header, section { background: white; border: 1px solid #dce4eb; border-radius: .75rem;
padding: 1.2rem 1.5rem; margin-bottom: 1rem; overflow-wrap: anywhere; }
h1, h2 { line-height: 1.2; margin-top: 0; }
a { color: #184e88; } time { font-variant-numeric: tabular-nums; font-weight: 600; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; vertical-align: top; padding: .5rem; border-bottom: 1px solid #dce4eb; }
.person { display: grid; grid-template-columns: 3.5rem 1fr; gap: .8rem; margin: 1rem 0; }
.gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 13rem), 1fr)); gap: 1rem; }
.gallery h3, .gallery p { margin: .25rem 0; }
.gallery .spelling { color: #526274; font-size: .875rem; }
article img { max-width: 96px; border-radius: .35rem; }
.person img { max-width: 100%; border-radius: .35rem; }
.person svg { display: block; width: 100%; height: 16px; }
.person p { margin: .25rem 0; }
"""


def redact_text(value: str) -> str:
    key = os.environ.get("VIB_LLM_API_KEY")
    return value.replace(key, "[redacted]") if key else value


def _redact(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    return value


def timestamp(seconds: float) -> str:
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _html_text(value) -> str:
    return escape(str(value)) if value is not None else "—"


def _source_link(url) -> str:
    if url and http_url(url):
        escaped = escape(url)
        return f'<a href="{escaped}" rel="noreferrer">{escaped}</a>'
    return _html_text(url) if url else "Local file"


def _thumbnail(thumbnail, directory):
    if thumbnail and re.fullmatch(r"faces/person-[a-z]+\.jpg", thumbnail):
        file = directory / thumbnail
        if file.is_file():
            encoded = base64.b64encode(file.read_bytes()).decode("ascii")
            return f'<img src="data:image/jpeg;base64,{encoded}" alt="Sample face crop">'
    return ""


def _people_seen(brief):
    people = brief.get("people", [])
    stamps = [sorted(set(person["appearances"])) for person in people]
    gaps = [[right - left for left, right in zip(times, times[1:])] for times in stamps]
    nearby = [gap for group in gaps for gap in group if gap <= 1]
    interval = median(nearby) if nearby else None
    linked = {link["person"]: link for link in brief.get("links", [])
              if link["status"] == "linked"}
    cards = {card["speaker"]: card for card in brief.get("cards", [])}
    gallery = []
    for person, times, differences in zip(people, stamps, gaps):
        on_screen = None
        if interval is not None and times:
            # Close each run with one sample interval and cap it at the clip end.
            duration = brief["duration"]
            on_screen = sum(min(gap, interval) if gap > min(1, 1.5 * interval) else gap
                            for gap in differences)
            on_screen += min(interval, max(0, duration - times[-1]))
        link = linked.get(person["label"], {})
        speaker = link.get("speaker")
        card = cards.get(speaker, {})
        gallery.append({
            "label": person["label"], "thumbnail": person["thumbnail"],
            "first_seen": person["first_seen"], "on_screen": on_screen,
            "count": person["count"], "linked_speaker": speaker,
            "link_confidence": link.get("confidence"),
            "role": identity_role(person.get("caption_role", []), card.get("assessment"), card.get("inferred_role")),
            **{key: card[key] for key in ("inferred_role", "role_evidence") if key in card},
            **{key: person[key] for key in ("name", "names", "caption_role", "caption_role_ocr", "spelling") if key in person},
        })
    return sorted(gallery, key=lambda row: (-(row["on_screen"] or 0), row["first_seen"], row["label"]))


def _gallery_facts(person):
    facts = [f'First seen {_sample_time(person["first_seen"])}']
    if person["on_screen"] is not None:
        facts.append(f'{person["on_screen"]:.1f}s estimated on screen')
    facts.append(f'{person["count"]} detections')
    if person["linked_speaker"] is not None:
        confidence = person.get("link_confidence")
        score = f" ({confidence:.0%} confidence)" if confidence is not None else ""
        facts.append(f'linked to {person["linked_speaker"]}{score}')
    return " · ".join(facts)


def _gallery_title(person):
    return f'{person["label"]} · {person["name"]}' if person.get("name") else person["label"]


def _role_quote(row):
    evidence = row.get("role_evidence")
    if evidence and row.get("role") == f'{row.get("inferred_role")} (inferred)':
        return f'Transcript · {_sample_time(evidence["timestamp"])} · “{evidence["quote"]}”'
    return None


def _assessment_text(card):
    assessment = card["assessment"]
    if assessment.startswith(("Host/Narrator", "Guest/Interviewee")) and card.get("role"):
        return card["role"] + "." if card["role"].endswith("(inferred)") else "Participant."
    return assessment


def _gallery_details(person):
    role = person.get("role") or identity_role(person.get("caption_role", []))
    if role:
        yield role
    if quote := _role_quote(person):
        yield quote
    if not person.get("name"):
        return
    rows = person.get("names", [])
    name = person["name"]
    agreed = any(row["name"] == name and row.get("caption_agreement") for row in rows)
    for source in ("transcript", "caption"):
        options = [row for row in rows if row["source"] == source and (
            row["name"] == name or (agreed and source == "caption" and _caption_agrees(row["name"], name))
        )]
        if options:
            evidence = max(options, key=lambda row: row["confidence"])["evidence"]
            quote = " ".join((evidence.get("translation") or evidence.get("quote") or evidence["text"]).split())
            if len(quote) > 68:
                quote = quote[:67].rstrip() + "…"
            yield f'{source} · {_sample_time(evidence["timestamp"])} · “{quote}”'


ON_SCREEN_NOTE = ("These names were shown on a caption card, but the person could not be "
                  "matched to a face or a voice in this video. Check the frame before relying on it.")


def _on_screen_text(row):
    role = f' · {row["role"]}' if row.get("role") else ""
    return (f'{row["name"]}{role} · caption at {timestamp(row["first_seen"])}'
            f' · read in {row["frames"]} frames')


def _gallery_spelling(person):
    changes = list(person.get("spelling", []))
    for row in person.get("names", []):
        if row["name"] == person.get("name"):
            changes.extend(row.get("spelling", []))
    return dict.fromkeys(map(_spelling_text, changes))


def _spelling_text(change):
    return f'OCR “{change["from"]}” → “{change["to"]}” · {change["evidence"]}'


def _name_text(row):
    evidence = row["evidence"]
    if row["source"] == "post":
        detail = f'mentioned in the post ({evidence["field"]})'
    else:
        quote = evidence.get("translation") or evidence.get("quote") or evidence["text"]
        detail = f'{_sample_time(evidence["timestamp"])} · “{quote}”'
    if row.get("count", 1) > 1:
        detail += f' · {row["count"]} occurrences'
        if "first_timestamp" in row:
            detail += f' ({_sample_time(row["first_timestamp"])}–{_sample_time(row["last_timestamp"])})'
    if aliases := row.get("aliases"):
        detail += " · aliases " + ", ".join(dict.fromkeys(alias["name"] for alias in aliases))
    return " · ".join([
        f'{row["name"]} · {row["source"]} · {detail} · {row["confidence"]:.0%} confidence',
        *map(_spelling_text, row.get("spelling", [])),
    ])


def _html_names(rows):
    return "".join(f"<p>{_html_text(_name_text(row))}</p>" for row in rows)


def _timeline(person: dict, duration: float, directory: Path) -> str:
    def position(stamp):
        return 100 * min(1, max(0, stamp / (duration or 1)))

    image = _thumbnail(person["thumbnail"], directory)
    markers = "".join(
        f'<line x1="{position(stamp):.4f}%" x2="{position(stamp):.4f}%" '
        'y1="1" y2="15" stroke="#184e88" stroke-width="3" />'
        for stamp in person["appearances"]
    )
    stamps = ", ".join(_sample_time(stamp) for stamp in person["appearances"])
    return f"""<div class="person"><div>{image}</div><div>
<strong>{_html_text(person["label"])}</strong>
<p>{timestamp(person["first_seen"])} – {timestamp(person["last_seen"])}
 · {int(person["count"])} detections</p>
<svg aria-hidden="true"><rect width="100%" height="16" fill="#e5edf5"/>
{markers}</svg><p>{stamps}</p></div></div>"""


def _time_list(items: list[dict]) -> str:
    if not items:
        return "<p>None recorded.</p>"
    return "<ul>" + "".join(
        f'<li><time>{timestamp(item["start"])}</time> {_html_text(item["text"])}</li>'
        for item in items
    ) + "</ul>"


def _link_text(link, name=None):
    confidence = link.get("confidence", 0)
    person = link.get("person")
    if person is None:
        reason = link.get("reason") or "insufficient evidence"
        if link.get("status") == "possible":
            return f'Face link: possible ({link["possible_person"]}, {reason}, {confidence:.0%} confidence)'
        return f"Face link: unlinked ({reason}, best candidate confidence {confidence:.0%})"
    methods = link.get("method", [])
    signals = link.get("signals", {})
    evidence = []
    if "on_screen" in methods:
        share = signals.get("presence", 0) * signals.get("coverage", 0)
        evidence.append(f"on screen {share:.0%} of speech")
    if "caption" in methods:
        evidence.append("caption match")
    if "sign_off" in methods:
        evidence.append("sign-off match")
    if "self_intro" in methods:
        evidence.append("self-introduction match")
    if "mouth_motion" in methods or not methods:
        motion = f'{link.get("overlap_seconds", 0):.1f}s mouth-motion overlap'
        if link.get("p_value") is not None:
            motion += f', r={link["correlation"]:.2f}, p={link["p_value"]:.3f}'
        evidence.append(motion)
    identity = f"{person} · {name}" if name else person
    details = ", ".join(evidence)
    return f"Face link: {identity} ({confidence:.0%} confidence, {details})"


def _card_title(card):
    return " · ".join(card[key] for key in ("speaker", "name", "role") if card.get(key))


def _html_entities(entities):
    rows = "".join(
        f'<dt>{_html_text(group)}</dt><dd>{_html_text(", ".join(values))}</dd>'
        for group, values in entities.items() if values
    )
    return f"<dl>{rows}</dl>" if rows else "<p>None recorded.</p>"


def _sample_time(seconds):
    milliseconds = round(seconds * 1000)
    return f"{timestamp(milliseconds // 1000)}.{milliseconds % 1000:03d}"


def _brief_appearance_text(appearance):
    stamps = ", ".join(_sample_time(stamp) for stamp in appearance["timestamps"])
    return f'{int(appearance["count"])} detections · {stamps}'


def _html_card(card, directory):
    return f"""<article>
<h3>{_html_text(_card_title(card))}</h3>{_thumbnail(card["thumbnail"], directory)}
{_html_names(card.get("names", []))}
{f"<p>{_html_text(quote)}</p>" if (quote := _role_quote(card)) else ""}
<p>{card["speaking_time"]:.1f}s speaking · {card["speaking_share"]:.0%} of speaking time</p>
<p>{_html_text(_link_text(card["link"], card.get("name")))}</p>
<h4>Main points</h4>{_time_list(card["main_points"])}
<h4>Notable claims</h4>{_time_list(card["claims"])}
<h4>Questions</h4>{_time_list(card["questions"])}
<h4>Entities mentioned</h4>{_html_entities(card["entities"])}
</article>"""


def _language_details(brief):
    detected = brief.get("language_detected")
    reason = brief.get("language_reason")
    if reason != "forced by --language" and (not detected or detected == brief["language"]):
        return []
    details = []
    if detected:
        probability = brief.get("language_detected_probability")
        confidence = f" ({probability:.0%} confidence)" if probability is not None else ""
        details.append(("Detected language", f"{detected}{confidence}"))
    if reason:
        details.append(("Language reason", reason))
    return details


def language_mix_text(brief):
    """One line on the languages heard, or None for a single-language video."""
    mix = brief.get("language_mix") or []
    if len(mix) < 2:
        return None
    parts = ", ".join(f'{row["name"]} {row["share"]:.0%}' for row in mix)
    return f"Languages heard: {parts} (each line of 2 seconds or more checked on its own)"


def _translated(brief) -> bool:
    return any(row.get("english_source") == MACHINE_TRANSLATION for row in brief["transcript"])


def _line_language(row) -> str:
    return language_name(row["language"]) if row.get("language") else ""


FIVE_WS_NOTE = ("Who, what, when and where come from evidence in this video. Why is an inferred "
                "assessment. The same summary is in intel.json, and stix.json holds a STIX 2.1 bundle "
                "for threat intel platforms.")


def _five_ws_sections(brief):
    intel = brief.get("intel") or five_ws(brief)
    return five_ws_lines(intel)


def _html_five_ws(brief):
    parts = []
    for heading, lines in _five_ws_sections(brief):
        items = "".join(f"<li>{_html_text(line)}</li>" for line in lines) or "<li>Nothing found.</li>"
        parts.append(f"<h3>{_html_text(heading)}</h3><ul>{items}</ul>")
    return (f'<section><h2>Who, what, when, where, why</h2><p>{_html_text(FIVE_WS_NOTE)}</p>'
            f'{"".join(parts)}</section>')


def _markdown_five_ws(brief):
    lines = ["## Who, what, when, where, why", "", _markdown_text(FIVE_WS_NOTE)]
    for heading, items in _five_ws_sections(brief):
        lines.extend(["", f"### {_markdown_text(heading)}", ""])
        lines.extend(f"- {_markdown_text(item)}" for item in items)
        if not items:
            lines.append("- Nothing found.")
    return [*lines, ""]


def _claims_note(brief):
    count = len(claim_rows(brief))
    if not count:
        return "No speaker claims were flagged, so claims.csv has headers only."
    noun = "claim" if count == 1 else "claims"
    return (f"{count} speaker {noun} exported to claims.csv as unverified, each with a suggested "
            "first check. Treat them as leads to verify, not as findings.")


def render_html(brief: dict, directory: Path) -> str:
    source = brief["source"]
    summary = brief["summary"]
    title = _html_text(source["title"])
    details = _language_details(brief)
    probability = None if details else brief["language_probability"]
    confidence = f" ({probability:.0%} confidence)" if probability is not None else ""
    language_details = "".join(
        f" · {label}: {_html_text(value)}" for label, value in details
    )
    rows = "".join(
        f'<tr><td><time>{timestamp(span["start"])}</time> – {timestamp(span["end"])}</td>'
        f'<td>{_html_text(span.get("speaker"))}</td><td>{_html_text(_line_language(span))}</td>'
        f'<td>{_html_text(span["text"])}</td><td>{_html_text(span["english"])}</td></tr>'
        for span in brief["transcript"]
    )
    transcript = (
        '<table><thead><tr><th>Time</th><th>Speaker</th><th>Language</th><th>Original</th><th>English</th></tr></thead>'
        f'<tbody>{rows}</tbody></table>' if rows else '<p>No speech transcript available.</p>'
    )
    if _translated(brief):
        transcript = f"<p>{_html_text(TRANSLATION_NOTE)}</p>{transcript}"
    mix = language_mix_text(brief)
    mix_html = f"<p>{_html_text(mix)}</p>" if mix else ""
    people = "".join(_timeline(person, brief["duration"], directory) for person in brief["people"])
    note = f'<p>{_html_text(summary["note"])}</p>' if summary["note"] else ""
    cards = brief.get("cards", [])
    assessments = "".join(
        f'<li><strong>{_html_text(card["speaker"])}</strong> · {_html_text(_assessment_text(card))}</li>'
        for card in cards
    )
    speaker_note = brief.get("speaker_note")
    speaker_status = f'<p>{_html_text(speaker_note)}</p>' if speaker_note else ""
    appearances = "".join(
        f'<li>{_html_text(_brief_appearance_text(item))}</li>'
        for item in brief.get("brief_appearances", [])
    )
    brief_note = f"<h3>Brief appearances</h3><ul>{appearances}</ul>" if appearances else ""
    card_html = "".join(_html_card(card, directory) for card in cards)
    ai_people = "".join(
        f'<article><h3>{_html_text(person["speaker"])}</h3>'
        f'<p>{_html_text(person["summary"])}</p><p>{_html_text(person["stance"])}</p>'
        f'{_time_list(person["key_claims"])}</article>'
        for person in summary.get("ai_people", [])
    )
    ai_label = f'<p><strong>{_html_text(ASSESSMENT)}</strong></p>' if brief.get("summarizer") == "codex" else ""
    gallery = brief["people_seen"] if "people_seen" in brief else _people_seen(brief)
    gallery_html = "".join(
        f'<article><h3>{_html_text(_gallery_title(person))}</h3>{_thumbnail(person["thumbnail"], directory)}'
        f'<p>{_html_text(_gallery_facts(person))}</p>'
        + "".join(f"<p>{_html_text(detail)}</p>" for detail in _gallery_details(person))
        + "".join(f'<p class="spelling">{_html_text(note)}</p>' for note in _gallery_spelling(person))
        + "</article>"
        for person in gallery
    )
    on_screen = "".join(f"<li>{_html_text(_on_screen_text(row))}</li>"
                        for row in brief.get("named_on_screen", []))
    on_screen_html = (f"<h3>Named on screen only</h3><p>{_html_text(ON_SCREEN_NOTE)}</p><ul>{on_screen}</ul>"
                      if on_screen else "")
    candidates = _html_names(row for row in brief.get("names", []) if row["status"] != "assigned")
    ocr_status = f'<p>{_html_text(brief["ocr_status"])}</p>' if brief.get("ocr_status") else ""
    appendix = _time_list(brief.get("sampled_frames", []))
    provenance = "".join(
        f"<tr><th>{_html_text(label)}</th><td>{_html_text(value)}</td></tr>"
        for label, value in provenance_rows(brief.get("provenance"))
    )
    provenance_html = (
        f"<section><h2>Provenance</h2><table><tbody>{provenance}</tbody></table>"
        f"<p>{_html_text(PROVENANCE_NOTE)}</p></section>" if provenance else ""
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} | Video Intel Brief</title><style>{CSS}</style></head>
<body><header><h1>{title}</h1>
<p>Source: {_source_link(source["url"])} · Uploader: {_html_text(source["uploader"])}
 · License: {_html_text(source["license"])}</p>
<p>Language: {_html_text(brief["language"])}{confidence}{language_details}
 · Duration: {timestamp(brief["duration"])}</p>{mix_html}</header>
{provenance_html}
{_html_five_ws(brief)}
<section><h2>Topic: {_html_text(brief.get("topic", summary.get("topic")))}</h2>{ai_label}
<h3>What this video is about</h3><p>{_html_text(brief.get("about", summary.get("about")))}</p>
<h3>{_html_text(ASSESSMENT_HEADING)}</h3>
{f"<ul>{assessments}</ul>" if assessments else "<p>No speaker assessments available.</p>"}{speaker_status}</section>
<section><h2>Summary</h2>{ai_label}<p>{_html_text(summary["text"])}</p>{note}
<h3>Key points</h3>{_time_list(summary["key_points"])}</section>
<section><h2>People seen</h2>
<p>{GALLERY_NOTE}</p>
{f'<div class="gallery">{gallery_html}</div>' if gallery_html else "<p>No face appearances recorded.</p>"}
{on_screen_html}
{("<h3>Name candidates</h3>" + candidates) if candidates else ""}{ocr_status}</section>
<section><h2>People cards</h2>
<p>Face links are anonymous estimates from on-screen timing, caption and transcript evidence, and mouth motion within this video.</p>
{card_html or "<p>No speaker cards available.</p>"}
{(ai_label + ai_people) if ai_people else ""}</section>
<section><h2>Key moments</h2>{_time_list(brief["moments"])}
<p>{_html_text(_claims_note(brief))}</p>
<details><summary>Appendix: sampled frames</summary>{appendix}</details></section>
<section><h2>People-appearance timeline</h2>
<p>Faces are grouped anonymously by visual similarity within this run.</p>
{people or "<p>No face appearances recorded.</p>"}{brief_note}</section>
<section><h2>Entities</h2>{_html_entities(brief.get("entities", summary["entities"]))}</section>
<section><h2>Full transcript</h2>{transcript}</section></body></html>
"""


def _markdown_text(value) -> str:
    # Keep quotes literal: an entity such as &#x27; would have its # escaped below.
    text = (escape(str(value), quote=False) if value is not None else "—").replace("\n", " ").replace("\r", " ")
    return re.sub(r"([\\`*_{}\[\]()#+.!|~:\-])", r"\\\1", text)


def _markdown_items(lines, heading, items):
    lines.extend(["", heading, ""])
    lines.extend(f'- {timestamp(item["start"])} {_markdown_text(item["text"])}' for item in items)
    if not items:
        lines.append("None recorded.")


def _markdown_entities(lines, entities):
    rows = [f'- {_markdown_text(group)}: {_markdown_text(", ".join(values))}'
            for group, values in entities.items() if values]
    lines.extend(rows or ["None recorded."])


def _markdown_provenance(provenance):
    rows = provenance_rows(provenance)
    if not rows:
        return []
    lines = ["## Provenance", "", "| Field | Value |", "| --- | --- |"]
    lines.extend(f"| {_markdown_text(label)} | {_markdown_text(value)} |" for label, value in rows)
    return [*lines, "", _markdown_text(PROVENANCE_NOTE), ""]


def render_markdown(brief: dict) -> str:
    source = brief["source"]
    summary = brief["summary"]
    cards = brief.get("cards", [])
    details = _language_details(brief)
    probability = None if details else brief["language_probability"]
    lines = [
        f'# {_markdown_text(source["title"])}', "",
        f'Source: {_markdown_text(source["url"] or "Local file")}',
        f'Uploader: {_markdown_text(source["uploader"])}',
        f'License: {_markdown_text(source["license"])}',
        f'Language: {_markdown_text(brief["language"])}',
        *([f'Language confidence: {probability:.0%}'] if probability is not None else []),
        *(f"{label}: {_markdown_text(value)}" for label, value in details),
        *([f'Languages heard: {_markdown_text(language_mix_text(brief).removeprefix("Languages heard: "))}']
          if language_mix_text(brief) else []),
        f'Duration: {timestamp(brief["duration"])}', "",
        *_markdown_provenance(brief.get("provenance")),
        *_markdown_five_ws(brief),
        f'## Topic: {_markdown_text(brief.get("topic", summary.get("topic")))}', "",
        "### What this video is about", "",
        *([ASSESSMENT, ""] if brief.get("summarizer") == "codex" else []),
        _markdown_text(brief.get("about", summary.get("about"))), "",
        f"### {ASSESSMENT_HEADING}", "",
    ]
    lines.extend(f'- {_markdown_text(card["speaker"])} · {_markdown_text(_assessment_text(card))}' for card in cards)
    if not cards:
        lines.append("No speaker assessments available.")
    if brief.get("speaker_note"):
        lines.extend(["", _markdown_text(brief["speaker_note"])])
    lines.extend(["", "## Summary", "", _markdown_text(summary["text"])])
    if brief.get("summarizer") == "codex":
        lines[-1:-1] = [ASSESSMENT, ""]
    if summary["note"]:
        lines.extend(["", _markdown_text(summary["note"])])
    _markdown_items(lines, "### Key points", summary["key_points"])
    gallery = brief["people_seen"] if "people_seen" in brief else _people_seen(brief)
    lines.extend(["", "## People seen", "", GALLERY_NOTE])
    if not gallery:
        lines.extend(["", "No face appearances recorded."])
    for person in gallery:
        lines.extend(["", f'### {_markdown_text(_gallery_title(person))}', "",
                      _markdown_text(_gallery_facts(person))])
        lines.extend(f'\n- {_markdown_text(detail)}' for detail in _gallery_details(person))
        lines.extend(f'\n- *{_markdown_text(note)}*' for note in _gallery_spelling(person))
        thumbnail = person["thumbnail"]
        if thumbnail and re.fullmatch(r"faces/person-[a-z]+\.jpg", thumbnail):
            lines.extend(["", f"![Sample face crop]({thumbnail})"])
    if brief.get("named_on_screen"):
        lines.extend(["", "### Named on screen only", "", _markdown_text(ON_SCREEN_NOTE), ""])
        lines.extend(f'- {_markdown_text(_on_screen_text(row))}' for row in brief["named_on_screen"])
    candidates = [row for row in brief.get("names", []) if row["status"] != "assigned"]
    if candidates:
        lines.extend(["", "### Name candidates", ""])
        lines.extend(f'- {_markdown_text(_name_text(row))}' for row in candidates)
    if brief.get("ocr_status"):
        lines.extend(["", _markdown_text(brief["ocr_status"])])
    lines.extend(["", "## People cards", "",
                  "Face links are anonymous estimates from on-screen timing, caption and transcript evidence, and mouth motion within this video."])
    if not cards:
        lines.extend(["", "No speaker cards available."])
    for card in cards:
        lines.extend(["", f'### {_markdown_text(_card_title(card))}', "",
                      f'{card["speaking_time"]:.1f}s speaking · {card["speaking_share"]:.0%} of speaking time',
                      _markdown_text(_link_text(card["link"], card.get("name")))])
        lines.extend(f'\n- {_markdown_text(_name_text(row))}' for row in card.get("names", []))
        if quote := _role_quote(card):
            lines.append(f"\n- {_markdown_text(quote)}")
        thumbnail = card["thumbnail"]
        if thumbnail and re.fullmatch(r"faces/person-[a-z]+\.jpg", thumbnail):
            lines.extend(["", f"![Sample face crop]({thumbnail})"])
        for heading, field in [("Main points", "main_points"), ("Notable claims", "claims"), ("Questions", "questions")]:
            _markdown_items(lines, f"#### {heading}", card[field])
        lines.extend(["", "#### Entities mentioned", ""])
        _markdown_entities(lines, card["entities"])
    if summary.get("ai_people"):
        lines.extend(["", f"### {ASSESSMENT}"])
    for person in summary.get("ai_people", []):
        lines.extend(["", f'#### {_markdown_text(person["speaker"])}', "",
                      _markdown_text(person["summary"]), "", _markdown_text(person["stance"])])
        _markdown_items(lines, "##### Key claims", person["key_claims"])
    _markdown_items(lines, "## Key moments", brief["moments"])
    lines.extend(["", _markdown_text(_claims_note(brief))])
    lines.extend(["", "<details><summary>Appendix: sampled frames</summary>",
                  _time_list(brief.get("sampled_frames", [])), "</details>"])
    lines.extend(["", "## People-appearance timeline", "",
                  "Faces are grouped anonymously by visual similarity within this run.", ""])
    for person in brief["people"]:
        stamps = ", ".join(_sample_time(stamp) for stamp in person["appearances"])
        lines.append(f'- {_markdown_text(person["label"])} ({person["count"]} detections): {stamps}')
    if not brief["people"]:
        lines.append("No face appearances recorded.")
    if brief.get("brief_appearances"):
        lines.extend(["", "### Brief appearances", ""])
        lines.extend(f'- {_brief_appearance_text(item)}' for item in brief["brief_appearances"])
    lines.extend(["", "## Entities", ""])
    _markdown_entities(lines, brief.get("entities", summary["entities"]))
    lines.extend(["", "## Full transcript", ""])
    if _translated(brief):
        lines.extend([_markdown_text(TRANSLATION_NOTE), ""])
    lines.extend(["| Time | Speaker | Language | Original | English |", "| --- | --- | --- | --- | --- |"])
    for row in brief["transcript"]:
        lines.append(f'| {timestamp(row["start"])} – {timestamp(row["end"])} | '
                     f'{_markdown_text(row.get("speaker"))} | {_markdown_text(_line_language(row))} | '
                     f'{_markdown_text(row["text"])} | {_markdown_text(row["english"])} |')
    return "\n".join(lines) + "\n"


def write_reports(brief: dict, directory: Path, *, timing_start=None) -> None:
    started = perf_counter()
    merge_linked_identities(brief.get("people", []), brief.get("cards", []), brief.get("links", []))
    brief["people_seen"] = _people_seen(brief)
    clean = _redact(brief)
    clean["intel"] = five_ws(clean)
    outputs = {
        "brief.html": render_html(clean, directory),
        "brief.md": render_markdown(clean),
    }
    for name, content in outputs.items():
        (directory / name).write_text(content, encoding="utf-8")
    # The byte-order mark lets Excel open non-English quotes correctly.
    (directory / "claims.csv").write_text(claims_csv(clean), encoding="utf-8-sig")
    write_intel(clean, directory)
    if timing_start is not None:
        now = perf_counter()
        brief["timings"].update(report_writing=now - started, total=now - timing_start)
        clean["timings"] = brief["timings"]
    (directory / "brief.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")


def write_intel(brief: dict, directory: Path) -> dict:
    """Write intel.json (who/what/when/where/why) and stix.json (STIX 2.1 bundle)."""
    intel = brief.get("intel") or five_ws(brief)
    (directory / "intel.json").write_text(json.dumps(intel, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    (directory / "stix.json").write_text(
        json.dumps(stix_bundle(brief, intel), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return intel
