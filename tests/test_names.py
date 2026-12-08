import json
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pytest

from vib import cli, names
from vib.report import CSP, _html_names, _markdown_text
from vib.visual import Detection


def _brief(transcript=(), source=None):
    return {
        "transcript": list(transcript),
        "speakers": [{"speaker": speaker} for speaker in ("Speaker 1", "Speaker 2")],
        "cards": [{"speaker": speaker} for speaker in ("Speaker 1", "Speaker 2")],
        "links": [{"speaker": f"Speaker {number}", "status": "linked", "person": f"Person {letter}"}
                  for number, letter in [(1, "B"), (2, "A")]],
        "people": [{"label": label} for label in ("Person A", "Person B")],
        "source": source or {"url": None},
    }


def _span(speaker, text, start):
    return {"speaker": f"Speaker {speaker}", "text": text, "start": start}


def test_names_follow_the_introduced_speaker_and_face():
    brief = _brief([_span(1, "Hello, I’m Neris.", 1.25), _span(2, "my name is Tav", 5),
                    _span(1, "I’m with Samir", 6), _span(1, "thank you, Tav", 7)])

    names.apply_names(brief, [], {})

    assert [row["name"] for row in brief["speakers"]] == ["Neris", "Tav"]
    assert [row["name"] for row in brief["cards"]] == ["Neris", "Tav"]
    assert [row["name"] for row in brief["people"]] == ["Tav", "Neris"]
    neris = brief["people"][1]["names"][0]
    assert neris["source"] == "transcript"
    assert neris["evidence"] == {"quote": "Hello, I’m Neris.", "timestamp": 1.25}
    assert 0 <= neris["confidence"] <= 1
    assert {(row["name"], row["speaker"]) for row in brief["names"]} == {
        ("Neris", "Speaker 1"), ("Tav", "Speaker 2")
    }


def test_address_is_unassigned_with_multiple_possible_addressees():
    brief = _brief([_span(1, "So Tav, how are you?", 1)])
    brief["speakers"].append({"speaker": "Speaker 3"})

    names.apply_names(brief, [], {})

    assert brief["names"][0]["name"] == "Tav"
    assert brief["names"][0]["speaker"] is None
    assert brief["names"][0]["status"] == "candidate"


def test_translated_introductions_prefer_english_and_keep_spelling_variants():
    brief = _brief([
        _span(1, "Je suis Viame Van Veld.", 0),
        {**_span(1, "Bonjour, je suis Viame Van Veld et je suis avec Samir.", 1),
         "english": "Hello, I'm Vianne Van Veld, and I'm with Samir."},
        {**_span(2, "Je m'appelle Samir Darvane, je suis valdrellois.", 10),
         "english": "My name is Samir Darvane, I'm from Valdrel."},
        _span(1, "So Samir, can you tell us more?", 25),
    ])

    names.apply_names(brief, [], {})

    assert [row["name"] for row in brief["speakers"]] == ["Vianne van Veld", "Samir Darvane"]
    assert [row["name"] for row in brief["people"]] == ["Samir Darvane", "Vianne van Veld"]
    assert [(row["name"], row["speaker"]) for row in brief["names"]] == [
        ("Viame van Veld", "Speaker 1"), ("Vianne van Veld", "Speaker 1"),
        ("Samir Darvane", "Speaker 2"), ("Samir", "Speaker 2"),
    ]
    evidence = brief["names"][1]["evidence"]
    assert evidence["quote"] == brief["transcript"][1]["text"]
    assert evidence["translation"] == brief["transcript"][1]["english"]
    assert evidence["timestamp"] == 1


@pytest.mark.parametrize("text", ["I'm Moroccan.", "I am French.", "Je suis Marocain."])
def test_demonyms_are_not_names(monkeypatch, text):
    word = text.split()[-1].rstrip(".")
    monkeypatch.setattr(names, "extract_entities", lambda text: {"People-names": [word]})
    brief = _brief([_span(1, text, 0)])
    names.apply_names(brief, [], {})
    assert not brief["names"]


def test_post_names_are_candidates_and_local_filename_is_ignored(monkeypatch):
    def entities(text):
        candidates = ("Maya Lim", "Lena Fischer", "Check", "🇸🇬", "HiddenName")
        return {"People-names": [name for name in candidates if name in text]}

    monkeypatch.setattr(names, "extract_entities", entities)
    source = {"url": "https://example.test", "title": "Check 🇸🇬 #HiddenName #Hidden_Name Maya Lim",
              "description": "Hear from Maya Lim.", "uploader": "Lena Fischer"}
    brief = _brief(source=source)
    names.apply_names(brief, [], {})

    assert [(row["name"], row["evidence"]["field"]) for row in brief["names"]] == [
        ("Maya Lim", "title"), ("Lena Fischer", "uploader"),
    ]
    assert [item["field"] for item in brief["names"][0]["occurrences"]] == ["title", "description"]
    assert all(row["status"] == "mentioned in the post" and row["person"] is None
               and row["speaker"] is None for row in brief["names"])
    assert all("name" not in row for row in brief["people"] + brief["speakers"])
    source["url"] = None
    names.apply_names(brief, [], {})
    assert not brief["names"]


@pytest.mark.parametrize(("second_x", "second_size", "expected"), [
    (280, 25, "Person A"), (280, 85, "Person A"), (100, 85, None),
])
def test_caption_spatial_attachment(second_x, second_size, expected):
    first = Detection(3, None, None, (0, 0, 90, 90), None)
    other = Detection(3, None, None, (second_x, 0, second_size, second_size), None)
    detections = {"Person A": [first], "Person B": [other]}
    brief = _brief()
    brief["ocr_hits"] = [_hit("Neris Velan", 3), _hit("Senior Manager", 3, y=241)]
    names.apply_names(brief, [first, other], detections)
    row, = brief["names"]
    assert row["source"] == "caption" and row["person"] == expected
    assert row["evidence"]["timestamp"] == 3
    if expected:
        names.apply_names(brief, [first, other], {"Person B": [first], "Person A": [other]})
        assert brief["names"][0]["person"] == "Person B"


def test_ocr_samples_face_frames_once_and_serializes_hits(monkeypatch):
    scanned = []
    def engine(frame):
        scanned.append(frame.shape[0])
        top = 3
        return SimpleNamespace(
            boxes=np.array([[[0, top], [50, top], [50, top + 10], [0, top + 10]]]),
            txts=("Neris Velan",),
            scores=(np.float32(0.875),),
        )

    monkeypatch.setattr(names, "_ocr_engine", lambda **kwargs: engine)
    monkeypatch.setattr(names, "_recovery_stamps", lambda *args: set())
    def frames(media, *, selected):
        assert selected == {3, 5.5, 8, 10.5}
        return [(stamp, np.full((120, 1280, 3), 0 if stamp < 8 else 120, dtype=np.uint8))
                for stamp in sorted(selected)]

    monkeypatch.setattr(names, "keyframes", frames)
    rows = [Detection(stamp, None, None, (0, 0, 90, 90), None)
            for stamp in (3, 3.5, 5, 5.5, 8, 10.5)]
    hits, status = names.read_captions(None, {"Person A": rows})

    assert status == "OCR complete (2 calls, 0 recovery calls, 2 cached frames)"
    assert scanned == [24, 24]
    assert {hit["timestamp"] for hit in hits} == {3.0, 5.5, 8.0, 10.5}
    assert json.loads(json.dumps(hits)) == hits
    hit = hits[0]
    assert hit["lower_third"] is True
    assert hit["box"][:2] == [[0, 78], [100, 78]]
    assert type(hit["confidence"]) is float
    assert all(type(coordinate) is float for point in hit["box"] for coordinate in point)


def test_ocr_model_load_failure_is_optional(monkeypatch):
    def unavailable(**kwargs):
        raise OSError("model download failed")

    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=unavailable))
    monkeypatch.setattr(names, "keyframes", lambda *args, **kwargs: pytest.fail("decoded media"))
    row = Detection(3, None, None, (0, 0, 90, 90), None)
    assert names.read_captions(None, {"Person A": [row]}) == ([], "OCR unavailable (0 calls)")


def test_no_names_cli_skips_extraction(monkeypatch, synthetic_media, fake_whisper, fake_faces, tmp_path):
    detector, embedder = fake_faces
    analyze = cli.analyze
    monkeypatch.setattr(cli, "analyze", lambda *args, **kwargs: analyze(
        *args, **kwargs, model_factory=fake_whisper, detector=detector, embedder=embedder,
    ))
    monkeypatch.setattr(cli, "read_captions", lambda *args: pytest.fail("OCR ran"))
    monkeypatch.setattr(cli, "apply_names", lambda *args: pytest.fail("name extraction ran"))
    assert cli.main(["analyze", str(synthetic_media[0]), "--out", str(tmp_path),
                     "--no-names", "--no-speakers"]) == 0
    assert cli.main(["relink", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "brief.json").read_text())
    assert report["names_enabled"] is False
    assert "names" not in report and "ocr_hits" not in report
    assert report["people_seen"]
    assert all(row["label"].startswith("Person ") and "name" not in row
               for row in report["people_seen"])


def test_name_evidence_is_escaped():
    evidence = names._record("Neris < &", "caption", {"text": "<script>&", "timestamp": 0}, 0.8)
    html = _html_names([evidence])
    assert "Neris &lt; &amp;" in html and "&lt;script&gt;&amp;" in html
    assert "Neris &lt; &amp;" == _markdown_text("Neris < &")
    assert "img-src data:" in CSP


def _hit(text, stamp, x=10, y=220):
    return {"text": text, "timestamp": stamp, "lower_third": True, "confidence": 0.95,
            "box": [[x, y], [x + 65, y], [x + 65, y + 20], [x, y + 20]]}


def test_lone_names_only_survive_as_repeated_candidates():
    hits = [_hit("Daven Sorel", 2), _hit("Daven Sorel", 4), _hit("Vianne Van Veld", 4),
            _hit("We checked the results.", 4, y=241)]
    rows = list(names._caption_names(hits, {}, defaultdict(dict)))
    assert {(row["name"], row["person"]) for row in rows} == {("Daven Sorel", None)}


def test_caption_filters_and_clusters_variants():
    lines = ["#HarbourForum", "@HarbourForum", "TOTAL SOLUBLE SOLIDS",
             "TITRATABLE ACIDITY", "Medical Centre", "Tarnmere Hospital", "ORANGE JUICE",
             "Lena Fischer", "Arjun Rao", "MAYA VELIN", "MAYA VELINN", "MAYE VELIN"]
    hits = [_hit(text, index * 5 + repeat * 2)
            for index, text in enumerate(lines) for repeat in range(2)]
    hits.append(_hit("MAYA VELIN", 100))
    rows = list(names._caption_names(hits, {}, defaultdict(dict)))
    assert {row["name"] for row in rows} == {
        "Lena Fischer", "Arjun Rao", "Maya Velin", "Total Soluble Solids",
        "Titratable Acidity", "Tarnmere Hospital", "Orange Juice",
    }
    assert all(row["person"] is None for row in rows)


def test_credit_roll_excludes_copyright_frame_and_changing_name_lists():
    frames = [
        (80, ["Neris Velan", "Senior Manager", "Copyright 2040"]),
        (84, ["Neris Velan", "Oren Talwick", "Taren Vey"]),
        (90, ["Daven Sorel", "Oren Talwick", "Senior Manager", "00"]),
        (93, ["Neris Velan", "Taren Vey", "Senior Manager", "00"]),
    ]
    hits = [_hit(text, stamp, y=220 + index * 21)
            for stamp, lines in frames for index, text in enumerate(lines)]
    roles = defaultdict(dict)
    targets = {stamp: [((0, 0, 80, 80), {"Person A"})] for stamp, _ in frames}
    assert list(names._caption_names(hits, targets, roles, duration=100)) == []
    assert not roles


def test_caption_conflict_counts_distinct_frames_and_keeps_only_matching_roles():
    hits = [
        _hit("Neris Velan", 2), _hit("Host", 2, y=241), _hit("Director", 2, x=360, y=241),
        _hit("Neris Velan", 5), _hit("Host", 5, y=241),
        _hit("Oren Talwick", 8), _hit("Oren Talwick", 8), _hit("Chef", 8, y=241),
        _hit("Senior Manager", 11, y=241),
    ]
    targets = {stamp: [((0, 0, 80, 80), {"Person A"})] for stamp in (2, 5, 8, 11)}
    roles = defaultdict(dict)
    rows = list(names._caption_names(hits, targets, roles))
    assert {(row["name"], row["person"]) for row in rows} == {
        ("Neris Velan", "Person A"), ("Oren Talwick", None),
    }
    assert list(roles["Person A"].values()) == ["Host"]


def test_self_intro_wins_over_non_agreeing_caption(monkeypatch):
    brief = _brief([_span(2, "Je m'appelle Samir Darvane.", 0)])
    brief["ocr_hits"] = [_hit("NORA PALE", 0)]
    caption = names._record("NORA PALE", "caption", {"timestamp": 165.04}, 0.9, person="Person A")
    # Exercise display priority independently of caption filtering.
    monkeypatch.setattr(names, "_caption_names", lambda *args, **kwargs: iter([caption]))

    names.apply_names(brief, [], {})

    for row in (brief["people"][0], brief["speakers"][1], brief["cards"][1]):
        assert row["name"] == "Samir Darvane"
        assert caption in row["names"]


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("variants", [["MYA VELIN"], ["MYA VELIN", "MYA VELINN"]])
def test_caption_and_self_intro_agree_on_cleaner_name(monkeypatch, linked, variants):
    monkeypatch.setattr(names, "extract_entities", lambda text: {"People-names": []})
    brief = _brief([_span(2, "Je suis Maya Velin.", 0)])
    if not linked:
        brief["links"] = []
    hits = [hit for stamp, variant in enumerate(variants)
            for hit in (_hit(variant, stamp), _hit("Tarnmere Centre", stamp, y=241))]
    observations = [Detection(stamp, None, None, (0, 0, 90, 90), None)
                    for stamp in range(len(variants))]
    brief["ocr_hits"] = hits
    names.apply_names(brief, observations, {"Person A": observations})

    person = brief["people"][0]
    assert person["name"] == "Maya Velin"
    assert person["caption_role"] == ["Tarnmere Centre"]
    assert person["names"][0]["caption_agreement"]
    assert person["names"][0]["confidence"] > 0.95
    assert brief["speakers"][1]["name"] == "Maya Velin"


@pytest.mark.parametrize("prefix, display", [
    ("DR.", "Dr."), ("Prof", "Prof"), ("Assoc Prof", "Assoc Prof"),
    ("Associate Professor", "Associate Professor"), ("A/Prof", "A/Prof"),
    ("Mr.", "Mr."), ("Mrs", "Mrs"), ("Ms", "Ms"), ("Mdm", "Mdm"),
    ("Madam", "Madam"), ("Sir", "Sir"), ("Datuk", "Datuk"),
])
def test_caption_honorific_display_and_matching(prefix, display):
    title = f"{prefix} DORIAN VALE"
    assert names._name_key(title) == "dorian vale"
    assert not names._role_line(title, continuation=True)
    assert not names._role_line(prefix, continuation=True)
    hits = [_hit(title, 1), _hit("Lecturer", 1, y=241)]
    row, = names._caption_names(hits, {}, defaultdict(dict))
    assert row["name"] == f"{display} Dorian Vale"


def test_short_surname_requires_positioned_role_in_same_frame():
    hits = [_hit("TAVIA EU", 1), _hit("TAVIA EU", 2), _hit("EU", 1),
            _hit("Co-founder", 2, x=400, y=241), _hit("TAVIA EU", 3),
            _hit("Co-founder", 3, y=241), _hit("QFjooze", 3, y=262)]
    row, = names._caption_names(hits, {}, defaultdict(dict))
    assert row["name"] == "Tavia Eu" and row["evidence"]["timestamp"] == 3


def test_recovers_neighbor_caption_at_full_resolution(monkeypatch):
    scanned = []
    boxes = np.array([[[10, y], [100, y], [100, y + 18], [10, y + 18]]
                      for y in (0, 19, 38)])

    def engine(crop):
        scanned.append(crop.shape[1])
        if crop.shape[1] == 640:
            words = ("NURAH VELIN",)
        else:
            words = ("NORAH VELIN", "Co-founder", "TarnivoWorks")
        return SimpleNamespace(boxes=boxes[:len(words)], txts=words, scores=[.99] * len(words))

    def frames(media, *, selected, nearest=False):
        assert selected == ({8, 9, 11, 12} if nearest else {10})
        yield (12 if nearest else 10), np.full((360, 1280, 3), 70, np.uint8)

    monkeypatch.setattr(names, "_ocr_engine", lambda **kwargs: engine)
    monkeypatch.setattr(names, "keyframes", frames)
    observation = Detection(10, np.ones(2), None, (0, 0, 90, 90), None)
    hits, status = names.read_captions(None, {"Person A": [observation]})
    assert scanned == [640, 1280]
    assert "2 calls, 1 recovery calls" in status
    assert hits[-1]["box"][0] == [10, 254]
    roles = defaultdict(dict)
    rows = list(names._caption_names(hits, {12: [((0, 0, 90, 90), {"Person A"})]}, roles))
    assert {row["name"] for row in rows} == {"Norah Velin"}
    assert list(roles["Person A"].values()) == ["Co-founder", "TarnivoWorks"]


def test_caption_variants_can_match_on_short_tokens():
    assert names._caption_variant("LIOR VONG", "LIOR VANG")
    assert names._caption_variant("NURAH VELIN", "NORAH VELIN")


def test_caption_on_medoid_distant_face_stays_candidate():
    rows = [Detection(i, np.array([1, 0]) if i < 5 else np.array([0.2, 0.98]),
                      None, (0, 0, 90, 90), None) for i in range(6)]
    targets = names._caption_targets(rows, {"Person A": rows})
    hits = [_hit("Neris Velan", 5), _hit("Director", 5, y=241)]
    row, = names._caption_names(hits, targets, defaultdict(dict))
    assert row["person"] is None


def test_ocr_cache_tracks_last_scanned_crop_and_checks_small_text_regions():
    original = np.zeros((48, 192), np.uint8)
    changed = original.copy()
    changed[6:11, 20:23] = 180
    assert names._same_crop(original, original + 1)
    assert not names._same_crop(original, original + 3)
    assert not names._same_crop(original, changed)


def test_recovery_skips_positioned_blocks_confirmed_in_a_neighboring_sample():
    hits = [hit for stamp in (3, 5.5)
            for hit in (_hit("TAVIA EU", stamp), _hit("Co-founder", stamp, y=241))]
    assert names._recovery_stamps(hits, {3, 5.5}) == set()
    assert names._recovery_stamps(hits[:2], {3}, limit=2) == {2, 4}


def test_positioned_read_can_outvote_repeated_roleless_typo():
    hits = [_hit("NURAH VELIN", 1), _hit("NURAH VELIN", 2), _hit("NORAH VELIN", 3),
            _hit("Co-founder", 3, y=241)]
    assert {row["name"] for row in names._caption_names(hits, {}, defaultdict(dict))} == {"Norah Velin"}


@pytest.mark.parametrize(("spoken", "expected"), [
    ("I brought the news to QF Juice.", "QF Juice"),
    ("We spoke to the team.", "QFjooze"),
    ("The brand is QFJOOZE.", "QFjooze"),
])
def test_caption_affiliation_spelling(spoken, expected):
    brief = _brief([{**_span(1, "Original text.", 909.28), "english": spoken}])
    brief["ocr_hits"] = [_hit("TAVIA EU", 910), _hit("Co-founder", 910, y=241),
                         _hit("QFjooze", 910, y=262)]
    observation = Detection(910, None, None, (0, 0, 90, 90), None)
    names.apply_names(brief, [observation], {"Person A": [observation]})

    person = brief["people"][0]
    assert person["name"] == "Tavia Eu"
    assert person["caption_role"] == ["Co-founder", expected]
    if expected == "QF Juice":
        assert person["caption_role_ocr"] == ["Co-founder", "QFjooze"]
        assert person["spelling"] == [
            {"from": "QFjooze", "to": "QF Juice", "evidence": "transcript 00:15:09"},
        ]
        brief["transcript"] = []
        names.apply_names(brief, [observation], {"Person A": [observation]})
        assert person["caption_role"] == ["Co-founder", "QFjooze"]
    assert "spelling" not in person and "caption_role_ocr" not in person


def test_affiliation_consensus_counts_distinct_frames():
    brief = _brief()
    minority = _hit("QFjooze", 1, y=262)
    brief["ocr_hits"] = [minority] * 4 + [
        hit for stamp in (1, 2, 3) for hit in
        [_hit("TAVIA EU", stamp), _hit("Co-founder", stamp, y=241),
         *([_hit("QF Juice", stamp, y=262)] if stamp > 1 else [])]
    ]
    observations = [Detection(stamp, None, None, (0, 0, 90, 90), None) for stamp in (1, 2, 3)]
    names.apply_names(brief, observations, {"Person A": observations})

    person = brief["people"][0]
    assert person["caption_role"] == ["Co-founder", "QF Juice"]
    assert person["caption_role_ocr"] == ["Co-founder", "QFjooze", "QF Juice"]
    assert person["spelling"] == [
        {"from": "QFjooze", "to": "QF Juice", "evidence": "OCR frame consensus"},
    ]


@pytest.mark.parametrize(("raw", "alternates", "spoken", "role", "expected"), [
    ("Norah Velin", ["Norah Velin"], "Norah", None, "Norah Velin"),
    ("Dr Annabell Velan", ["Dr Annabelll Velan"], "Annabelle", None, "Dr Annabelle Velan"),
    ("Dr Annabell Velan", ["Dr Annabell Velan"] * 3, "Annabelle", None, "Dr Annabell Velan"),
    ("Dr Annabell Velan", [], "Annabelle", "Lecturer", "Dr Annabell Velan"),
    ("Dorian Vale", ["Dorian Vale"], "Dorian Vail", None, "Dorian Vale"),
])
def test_caption_personal_spelling(raw, alternates, spoken, role, expected):
    brief = _brief([_span(1, spoken, 2), _span(1, spoken.lower(), 9)])
    brief["ocr_hits"] = [_hit(raw, 1)]
    brief["ocr_hits"].extend(_hit(variant, index) for index, variant in enumerate(alternates, 2))
    if role:
        brief["ocr_hits"].append(_hit(role, 1, y=241))
    names.apply_names(brief, [], {})

    assert {row["name"] for row in brief["names"]} == {expected}
    if raw != expected:
        row = brief["names"][0]
        assert row["evidence"]["text"] == raw
        assert row["spelling"][0]["to"] == "Annabelle"


@pytest.mark.parametrize("role", [
    "Co-founder", "Senior Dietitian", "Lecturer", "Department of Food Science and Technology",
    "National University of Alder", "| Tarnmere Hospital",
])
def test_caption_role_terms_are_preserved(role):
    brief = _brief([_span(1, role.replace("e", "a", 1), 1)])
    brief["ocr_hits"] = [_hit("Neris Velan", 1), _hit(role, 1, y=241)]
    observation = Detection(1, None, None, (0, 0, 90, 90), None)
    names.apply_names(brief, [observation], {"Person A": [observation]})
    assert brief["people"][0]["caption_role"] == [role.lstrip("| ")]
    assert "spelling" not in brief["people"][0]


def test_caption_intervals_and_self_intro_are_available_before_any_links():
    from vib.linking import link_speakers

    transcript = [{**_span(1, "My name is Neris Velan.", 0), "end": 10}]
    speakers = [{"speaker": "Speaker 1"}]
    observations = [Detection(stamp, None, None, (0, 0, 90, 90), None)
                    for stamp in (6, 7, 30)]
    hits = [hit for stamp in (6, 7, 30)
            for hit in (_hit("NERIS VELAN", stamp), _hit("HOST", stamp, y=241))]
    faces = {"Person A": observations}
    events, intros, signoffs = names.caption_link_evidence(hits, observations, faces, transcript, speakers, 34)
    assert events == [("Person A", 6, 8.5), ("Person A", 30, 31.5)]
    assert not signoffs
    assert intros == {("Speaker 1", "Person A")}

    weak, = link_speakers(transcript, speakers, faces, duration=34, caption_events=events)
    linked, = link_speakers(transcript, speakers, faces, duration=34,
                           caption_events=events, intro_matches=intros)
    assert weak["person"] is None and weak["confidence"] < 0.5
    assert linked["person"] == "Person A" and linked["signals"]["intro_match"]


@pytest.mark.parametrize(("raw", "display"), [
    ("MAYA LIM", "Maya Lim"), ("COL ARJUN RAO", "COL Arjun Rao"),
    ("DR LENA VAN FISCHER III", "Dr Lena van Fischer III"),
    ("RANIA BINTI ZAVIR", "Rania binti Zavir"),
])
def test_display_casing_keeps_raw_name_evidence(raw, display):
    row, = names._caption_names([_hit(raw, 1), _hit("Lecturer", 1, y=241)], {}, defaultdict(dict))
    assert row["name"] == display
    assert row["evidence"]["text"] == raw


def test_candidate_occurrences_compact_without_losing_ocr_evidence():
    brief = _brief()
    brief["ocr_hits"] = [_hit("MAYA LIM", 2), _hit("MAYA LIM", 2),
                         _hit("MAYA LIM", 5), _hit("Maya Lim", 8)]
    names.apply_names(brief, [], {})
    row, = brief["names"]
    assert (row["name"], row["status"], row["count"]) == ("Maya Lim", "candidate", 3)
    assert (row["first_timestamp"], row["last_timestamp"]) == (2, 8)
    assert [sample["text"] for sample in row["occurrences"]] == ["MAYA LIM", "MAYA LIM", "Maya Lim"]
    assert "3 occurrences" in _html_names([row])


def test_assigned_caption_corrects_fuzzy_and_fused_mentions_and_keeps_originals():
    brief = _brief([{**_span(1, "Lena Fisher spoke to other guests.", 1),
                     "english": "LenaFischer discussed the results.", "end": 5}])
    brief["ocr_hits"] = [_hit("DR LENA FISCHER", 1), _hit("Lecturer", 1, y=241)]
    sample = Detection(1, None, None, (0, 0, 90, 90), None)
    names.apply_names(brief, [sample], {"Person B": [sample]})
    row, = brief["transcript"]
    assert row["text"] == "Lena Fischer spoke to other guests."
    assert row["english"] == "Lena Fischer discussed the results."
    assert row["text_original"] == "Lena Fisher spoke to other guests."
    assert row["english_original"] == "LenaFischer discussed the results."
    names.apply_names(brief, [], {})
    assert brief["transcript"][0]["text"] == "Lena Fisher spoke to other guests."
    assert "text_original" not in row


def test_summary_and_key_points_use_final_display_names_and_preserve_evidence():
    from vib.codex_summary import _prompt

    brief = _brief()
    brief["people"][0]["name"] = "Dr Lena Fischer"
    brief["summary"] = {
        "topic": "Lena Fisher · Coastal planning",
        "about": "Lena Fisher discussed a plan.",
        "text": "Lena Fisher's plan.",
        "key_points": [{"text": "Support for Lena Fisher grew.", "start": 1}],
        "entities": {},
    }
    final = names.display_names(brief)
    for short in (True, False):
        payload = json.loads(_prompt([], [], short=short, names=final).split("\n")[-1])
        assert payload["display_names"] == [{"name": "Dr Lena Fischer"}]
    names.correct_summary_names(brief)
    assert brief["topic"] == "Dr Lena Fischer · Coastal planning"
    assert brief["about"] == "Dr Lena Fischer discussed a plan."
    assert brief["summary"]["text"] == "Dr Lena Fischer's plan."
    point, = brief["summary"]["key_points"]
    assert point == {"text": "Support for Dr Lena Fischer grew.", "start": 1,
                     "text_original": "Support for Lena Fisher grew."}


def test_partial_mentions_keep_alias_evidence_and_abstain_on_a_shared_name():
    rows = [names._record(name, "transcript", {"timestamp": i}, 0.7)
            for i, name in enumerate(("Maera Voss", "Maera Trenn", "Maera", "Voss", "Voss Sorel",
                                      "Tren", "Elin Var Del", "Elin Var"))]
    merged = names._merge_partial_names(rows)
    by_name = {row["name"]: row for row in merged}
    assert "Maera" in by_name and "Voss" in by_name
    assert "Tren" not in by_name and "Elin Var" not in by_name
    assert by_name["Maera Trenn"]["aliases"] == [
        {"name": "Tren", "source": "transcript", "evidence": {"timestamp": 5}}
    ]
    assert by_name["Elin Var Del"]["aliases"][0]["name"] == "Elin Var"


def test_repeated_lowercase_transcript_phrase_stays_caption_candidate():
    from vib.spelling import TranscriptVocabulary

    vocabulary = TranscriptVocabulary([_span(1, "These are small circles.", stamp) for stamp in (1, 2)])
    hits = [_hit(text, stamp) | {"frame_size": [400, 300]}
            for stamp, text in [(1, "SMALL CIRCLES"), (2, "SMALL CIRCLES"),
                                (3, "ALERA QUINN"), (4, "ALERA QUINN")]]
    targets = {stamp: [((0, 0, 90, 90), {"A"})] for stamp in range(1, 5)}
    rows = names._caption_names(hits, targets, defaultdict(dict), vocabulary=vocabulary)
    assert {(row["name"], row["person"]) for row in rows} == {
        ("Small Circles", None), ("Alera Quinn", "A"),
    }
