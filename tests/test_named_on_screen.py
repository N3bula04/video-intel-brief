"""Names read from caption cards that could not be matched to a face or a voice."""
from collections import defaultdict
import json

import pytest

from tools import eval_score
from tools.replay_names import replay
from vib import cli, names
from vib.intel import five_ws, stix_bundle
from vib.report import render_html, render_markdown


def hit(text, stamp, *, y=370, x=100, width=150):
    return {
        "text": text, "timestamp": stamp, "confidence": 0.96, "lower_third": True,
        "frame_size": [800, 450],
        "box": [[x, y], [x + width, y], [x + width, y + 20], [x, y + 20]],
    }


def card(name, stamps, *, trusted=True, role=None, status="candidate", source="caption"):
    occurrences = [{"text": name, "timestamp": stamp, "source": source,
                    **({"role_text": [role]} if role else {})} for stamp in stamps]
    row = {"name": name, "source": source, "status": status, "speaker": None, "person": None,
           "evidence": occurrences[0], "occurrences": occurrences, "confidence": 0.9}
    if trusted:
        row["trusted_caption"] = True
    return row


def brief_with(*rows, duration=100, people=(), cards=()):
    return {"duration": duration, "names": list(rows), "people": list(people), "cards": list(cards)}


def test_keeps_a_trusted_card_read_in_two_frames_with_its_role():
    found = names.names_on_screen(brief_with(card("David Pocock", [20, 21], role="Independent Senator")))
    assert found == [{"name": "David Pocock", "role": "Independent Senator", "first_seen": 20,
                      "frames": 2, "caption": "David Pocock"}]


def test_skips_weak_or_misleading_cards():
    brief = brief_with(
        card("Single Frame", [10]),                         # read once
        card("Crowded Poster", [12, 13], trusted=False),    # caption reader did not trust it
        card("Quoted Post", [30 + step for step in range(0, 20, 2)]),  # on screen 18 s straight
        card("Closing Credit", [95, 96]),                   # last tenth of the video
        card("Maya Lim", [40, 41]),                         # already shown on a face
        card("Spoken Name", [50, 51], source="transcript"),  # not a caption
        card("Given Name", [60, 61], status="assigned"),    # already given to someone
        people=[{"label": "Person A", "name": "Maya Lim"}],
    )
    assert names.names_on_screen(brief) == []


def test_a_card_shown_twice_briefly_still_counts():
    found = names.names_on_screen(brief_with(card("Steven Chia", [10, 12, 80, 82])))
    assert [row["name"] for row in found] == ["Steven Chia"]


def test_title_lines_are_roles_not_names():
    for text in ("Independent Senator", "Health Economist", "Finance Minister", "Climate Scientist"):
        assert not names._caption_name(text)
        assert names._role_line(text)
    for text in ("Peter Singer", "Adam Bandt", "Jacqui Lambie"):
        assert names._caption_name(text)


def test_german_byline_without_its_colon():
    match = names.REPORT_CREDIT.match("Bericht Lorenz Schalling")
    assert "Bericht Lorenz Schalling"[match.end():] == "Lorenz Schalling"
    assert names.REPORT_CREDIT.match("Berichte aus Berlin") is None
    assert names.REPORT_CREDIT.match("Bericht: Lorenz Schalling")


def test_caption_card_without_faces_becomes_a_named_on_screen_entry():
    hits = [row for stamp in (20, 21)
            for row in (hit("David Pocock", stamp), hit("Independent Senator", stamp, y=393))]
    brief = {"duration": 100, "ocr_hits": hits, "transcript": [], "links": [], "names": [],
             "people": [], "cards": []}
    replay(brief)
    assert brief["named_on_screen"][0]["name"] == "David Pocock"
    assert brief["named_on_screen"][0]["role"] == "Independent Senator"
    roles = defaultdict(dict)
    row = next(iter(names._caption_names(hits, {}, roles, 100)))
    assert row["trusted_caption"] and row["evidence"]["role_text"] == ["Independent Senator"]


@pytest.fixture(scope="module")
def demo_brief(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    assert cli.main(["demo", "--out", str(out)]) == 0
    return out, json.loads((out / "brief.json").read_text(encoding="utf-8"))


def test_reports_intel_and_stix_show_the_name_as_caption_only(demo_brief):
    out, brief = demo_brief
    assert brief["named_on_screen"] == []  # the demo clip has no caption cards
    brief = {**brief, "named_on_screen": [{"name": "David Pocock", "role": "Independent Senator",
                                           "first_seen": 20, "frames": 2, "caption": "David Pocock"}]}
    for text in (render_html(brief, out), render_markdown(brief)):
        assert "Named on screen only" in text and "David Pocock" in text
        assert "could not be matched to a face or a voice" in text
    intel = five_ws(brief)
    person = next(row for row in intel["who"]["people"] if row["name"] == "David Pocock")
    assert person["name_source"] == "caption card only" and person["speaker"] is None
    bundle = stix_bundle(brief, intel)
    assert any(item.get("name") == "David Pocock" for item in bundle["objects"])


def test_scorer_counts_named_on_screen_names(tmp_path):
    (tmp_path / "labels").mkdir()
    (tmp_path / "runs/clip").mkdir(parents=True)
    (tmp_path / "videos.json").write_text(json.dumps(
        {"videos": [{"id": "clip", "split": "dev", "duration": 100}]}))
    (tmp_path / "labels/clip.json").write_text(json.dumps({
        "people": [{"name": "David Pocock", "aliases": [], "role": "Senator", "role_aliases": [],
                    "captioned": True, "speaks": True, "speaking_times": []}],
        "other_names": [], "speaker_count": 1, "speaker_count_range": [1, 1]}))
    (tmp_path / "runs/clip/brief.json").write_text(json.dumps({
        "people_seen": [], "cards": [], "names": [], "links": [], "transcript": [],
        "named_on_screen": [{"name": "David Pocock", "role": "Independent Senator"}]}))
    row = eval_score.score_video({"id": "clip", "split": "dev", "duration": 100},
                                 tmp_path / "labels", tmp_path / "runs", eval_score.FrontalScorer())
    assert row["name_recall"] == 1.0 and row["name_precision"] == 1.0 and row["role_accuracy"] == 1.0
