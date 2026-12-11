"""Who/what/when/where/why summary and STIX 2.1 export."""
import json

import pytest

from vib import cli
from vib.intel import STIX_CONFIDENCE, five_ws, stix_bundle


@pytest.fixture(scope="module")
def demo_brief(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    assert cli.main(["demo", "--out", str(out)]) == 0
    return out, json.loads((out / "brief.json").read_text(encoding="utf-8"))


def line(start, text, speaker="Speaker 1"):
    return {"start": start, "end": start + 4, "text": text, "english": text, "speaker": speaker}


def test_demo_who_what_when_where(demo_brief):
    _, brief = demo_brief
    intel = brief["intel"]
    assert [(row["name"], row["speaker"]) for row in intel["who"]["people"]] == [
        ("Ilsa Vardane", "Speaker 1"), ("Oren Kestle", "Speaker 2")]
    assert intel["who"]["people"][0]["evidence"]["time"] == "00:00:00"
    assert [row["name"] for row in intel["who"]["organisations"]] == ["Valdrel Transit Authority"]
    assert "the twenty-first of March" in [row["phrase"] for row in intel["when"]["mentioned"]]
    assert {"Veldrin Station", "Valdrel"} <= {row["name"] for row in intel["where"]["places"]}
    assert intel["what"]["claims_to_verify"] >= 1


def test_intent_is_always_a_labelled_assessment(demo_brief):
    _, brief = demo_brief
    why = brief["intel"]["why"]
    assert why["label"].startswith("Assessment (inferred")
    assert why["confidence"] in {"low", "moderate"}
    assert why["evidence"] and all(row["quote"] and row["time"] for row in why["evidence"])
    assert "not a conclusion" in why["caveat"]


def test_intent_reaches_moderate_only_with_clear_support():
    lines = [line(i * 4, text) for i, text in enumerate([
        "We must stop the new tower.", "You should write to the council.", "I believe this plan is wrong.",
        "It's time to stand up for the park.", "The weather was mild."])]
    why = five_ws({"transcript": lines})["why"]
    assert why["assessment"] == "The video's apparent aim is to persuade or advocate."
    assert why["confidence"] == "moderate"
    weak = five_ws({"transcript": lines[:1] + [line(30, "Reporting from the square, officials said it is calm.")]})
    assert weak["why"]["confidence"] == "low" and weak["why"]["alternatives"]


def test_no_cues_means_no_intent_claim():
    why = five_ws({"transcript": [line(0, "The weather was mild.")]})["why"]
    assert why["assessment"] is None and why["confidence"] is None
    assert "not assessed" in why["basis"]


def test_places_skip_people_dates_and_organisations():
    brief = {
        "transcript": [line(0, "I met Mara Quell in Valdrel on Monday at the Harbour Police office.")],
        "names": [{"name": "Mara Quell", "status": "assigned", "speaker": "Speaker 1", "source": "transcript",
                   "evidence": {"quote": "x", "timestamp": 0}}],
    }
    places = [row["name"] for row in five_ws(brief)["where"]["places"]]
    assert places == ["Valdrel"]


def test_stix_bundle_is_valid_and_traceable(demo_brief):
    stix2 = pytest.importorskip("stix2")
    _, brief = demo_brief
    bundle = stix_bundle(brief)
    stix2.parse(json.dumps(bundle), allow_custom=False)
    by_type = {}
    for item in bundle["objects"]:
        by_type.setdefault(item["type"], []).append(item)
    assert by_type["file"][0]["hashes"]["SHA-256"] == brief["provenance"]["sha256"]
    people = {item["name"] for item in by_type["identity"] if item["identity_class"] == "individual"}
    assert people == {"Ilsa Vardane", "Oren Kestle"}
    intent = [note for note in by_type["note"] if "assessment" in note.get("labels", [])]
    assert len(intent) == 1
    assert intent[0]["confidence"] == STIX_CONFIDENCE[brief["intel"]["why"]["confidence"]]
    report = by_type["report"][0]
    assert set(report["object_refs"]) <= {item["id"] for item in bundle["objects"]}


def test_file_observable_id_is_deterministic(demo_brief):
    _, brief = demo_brief
    first, second = stix_bundle(brief), stix_bundle(brief)
    file_id = [item["id"] for item in first["objects"] if item["type"] == "file"]
    assert file_id == [item["id"] for item in second["objects"] if item["type"] == "file"]


def test_reports_and_export_command(demo_brief, tmp_path):
    out, _ = demo_brief
    html = (out / "brief.html").read_text(encoding="utf-8")
    assert "<h2>Who, what, when, where, why</h2>" in html and "<h3>Why (intent)</h3>" in html
    assert "### Why \\(intent\\)" in (out / "brief.md").read_text(encoding="utf-8")
    (tmp_path / "brief.json").write_text((out / "brief.json").read_text(encoding="utf-8"), encoding="utf-8")
    assert cli.main(["export", str(tmp_path)]) == 0
    intel = json.loads((tmp_path / "intel.json").read_text(encoding="utf-8"))
    assert set(intel) == {"who", "what", "when", "where", "why"}
    assert json.loads((tmp_path / "stix.json").read_text(encoding="utf-8"))["type"] == "bundle"
    assert cli.main(["export", str(tmp_path / "missing")]) == 1
