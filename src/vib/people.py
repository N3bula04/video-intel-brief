"""Build anonymous speaker cards from each speaker's own transcript excerpts."""
import re

from .entities import extract_entities
from .summarize import extractive, rebuilt_sentences, sentences_from

ASSESSMENT_HEADING = "Assessment (inferred from their own words; may be wrong)"
CLAIM = re.compile(
    r"\b(?:i|we)\s+(?:think|believe|know|argue|feel|am|are|have|saw|found|recommend|remember|claim)\b"
    r"|\b(?:always|never)\b|\d", re.I,
)
QUESTION_START = re.compile(r"^(?:what|why|how|do|does|did|can|could|would|is|are|whether)\b", re.I)


def _question(text):
    opening = text.lstrip("\"'“‘")
    return text.rstrip("\"'”’").endswith("?") or (
        bool(opening) and opening[0].isupper() and bool(QUESTION_START.match(opening))
    )


def build_cards(transcript, speakers, links, people):
    by_speaker = {link["speaker"]: link for link in links}
    thumbnails = {person["label"]: person["thumbnail"] for person in people}
    total = sum(entry["speaking_time"] for entry in speakers or [])
    cards = []
    appearances = {}
    complete = {}
    for sentence in rebuilt_sentences(transcript):
        complete.setdefault(sentence["speaker"], []).append(sentence)
    for span in transcript:
        speaker = span.get("speaker")
        first, last = appearances.get(speaker, (span["start"], span["end"]))
        appearances[speaker] = min(first, span["start"]), max(last, span["end"])

    for entry in speakers or []:
        speaker = entry["speaker"]
        spans = [span for span in transcript if span.get("speaker") == speaker]
        sentences = sentences_from(spans)
        questions = [item for item in complete.get(speaker, []) if _question(item["text"])]
        statements = [item for item in sentences if not item["text"].endswith("?")]
        claims = [item for item in statements if CLAIM.search(item["text"])]
        link = by_speaker[speaker]
        english = "\n".join(span["english"] for span in spans if span.get("english"))
        cards.append({
            **entry,
            "speaking_share": entry["speaking_time"] / total if total else 0.0,
            "link": link,
            "thumbnail": thumbnails.get(link["person"]),
            "assessment": "Participant.",
            "question_ratio": len(questions) / len(sentences) if sentences else 0.0,
            "answer_time": sum((span["end"] - span["start"]) * (1 - sum(
                item["text"].endswith("?") for item in parts) / len(parts))
                for span in spans if (parts := sentences_from([span]))),
            "main_points": extractive(spans, top_k=4),
            "claims": claims,
            "questions": questions,
            "entities": extract_entities(english or "\n".join(span["text"] for span in spans)),
        })
    active = [card for card in cards if card["speaker"] in appearances]
    if not active:
        return cards
    turns = sorted((span for span in transcript if span.get("speaker") in appearances),
                   key=lambda span: span["start"])
    exchanges = {}
    for left, right in zip(turns, turns[1:]):
        text = (left.get("english") or left.get("text") or "").strip()
        response = (right.get("english") or right.get("text") or "").strip()
        if (left["speaker"] != right["speaker"] and _question(text)
                and response and not _question(response)):
            exchanges.setdefault(left["speaker"], []).append(right["speaker"])
    hosts = {speaker for speaker, answers in exchanges.items() if len(answers) >= 2}
    guests = {answer for speaker in hosts for answer in exchanges[speaker]}
    for card in cards:
        if card["speaker"] in hosts:
            card["assessment"] = "Host/Narrator (inferred)."
        elif card["speaker"] in guests:
            card["assessment"] = "Guest/Interviewee (inferred)."
    return cards


def identity_role(caption_roles, assessment=None, inferred_role=None):
    if caption_roles:
        return " · ".join(caption_roles)
    if inferred_role:
        return f"{inferred_role} (inferred)"
    if (assessment or "").startswith(("Host/Narrator (inferred)", "Guest/Interviewee (inferred)")):
        return assessment.rstrip(".")
    return None


def merge_linked_identities(people, cards, links):
    by_person = {person["label"]: person for person in people}
    by_speaker = {card["speaker"]: card for card in cards}
    for card in cards:
        card.pop("role", None)
        role = identity_role(card.get("caption_role", []), card.get("assessment"), card.get("inferred_role"))
        if role:
            card["role"] = role
    for link in links:
        if link["status"] != "linked" or link["person"] not in by_person:
            continue
        person = by_person[link["person"]]
        card = by_speaker.get(link["speaker"])
        if card is None:
            continue
        if person.get("name"):
            card["name"] = person["name"]
        card["role"] = identity_role(person.get("caption_role") or card.get("caption_role", []), card.get("assessment"),
                                     card.get("inferred_role"))
