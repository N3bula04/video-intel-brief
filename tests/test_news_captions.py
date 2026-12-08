from collections import defaultdict
from copy import deepcopy

import numpy as np
import pytest

from vib import names
from vib.linking import link_speakers
from vib.people import merge_linked_identities
from vib.report import _gallery_details, _people_seen
from vib.visual import Detection


def hit(text, stamp, x=100, y=370, width=150, height=20):
    return {
        "text": text, "timestamp": stamp, "confidence": 0.96, "lower_third": True,
        "frame_size": [800, 450],
        "box": [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
    }


def face(stamp, embedding=(1.0, 0.0), *, crop=None):
    return Detection(stamp, np.array(embedding), crop, (300, 20, 80, 90), None)


def test_name_only_lower_third_above_scrolling_ticker():
    headlines = [
        "Exchange prices rose today as regional markets gained ground",
        "prices rose today as regional markets gained ground after trading",
        "rose today as regional markets gained ground after trading resumed",
        "today as regional markets gained ground after trading resumed Monday",
    ]
    frames = {
        stamp: [hit("MAYA NG", stamp),
                hit(text, stamp, x=0, y=420, width=650),
                hit("Veldrin Exchange", stamp, x=670, y=420, width=130),
                hit("We can see the harbour.", stamp, x=280, y=393, width=240)]
        for stamp, text in enumerate(headlines, 1)
    }
    ticker = names._ticker_band(frames)
    assert ticker == (420, 20)
    for _, market, subtitle in (frame[1:] for frame in frames.values()):
        assert names._in_ticker(market, ticker)
        assert not names._in_ticker(subtitle, ticker)
    assert names._ticker_band({stamp: [hit("This is a recurring subtitle for the viewer.",
                                          stamp, x=150, y=420, width=500)]
                               for stamp in frames}) is None
    observations = [face(stamp) for stamp in frames]
    targets = names._caption_targets(observations, {"Person A": observations})
    roles = defaultdict(dict)
    rows = list(names._caption_names([h for frame in frames.values() for h in frame], targets, roles))
    assert {(row["name"], row["person"]) for row in rows} == {("Maya Ng", "Person A")}
    assert not roles


@pytest.mark.parametrize("prefix", ("COL", "LTC", "MAJ", "CPT", "BG", "Gen", "Adm", "Insp", "Supt"))
def test_rank_prefix_names_attach(prefix):
    role = "Director, Harbour Services Bureau"
    caption = f"{prefix} ARJUN RAO"
    targets = names._caption_targets([observation := face(1)], {"Person A": [observation]})
    roles = defaultdict(dict)
    row, = names._caption_names([hit(caption, 1), hit(role, 1, y=391)], targets, roles)
    assert row["person"] == "Person A"
    assert row["name"] == f"{prefix} Arjun Rao"
    assert names._name_key(row["name"]) == "arjun rao"
    assert list(roles["Person A"].values()) == [role]


def test_joined_names_and_changing_roles_use_frame_consensus():
    primary = "Director [Technology & Design], V7 Systems / ZVX, 2030"
    alternate = "Director, Harbour Services Bureau"
    hits = [hit(text, stamp, y=370 if is_name else 391)
            for stamp, caption, role in [(1, "TIAN LIWEN", f"Tile 4 {primary}"),
                                         (2, "TIAN LI WEN", primary),
                                         (3, "TIAN LI WEN", primary),
                                         (4, "TIAN LI WEN", alternate)]
            for text, is_name in [(caption, True), (role, False)]]
    observations = [face(stamp) for stamp in range(1, 5)]
    targets = names._caption_targets(observations, {"Person A": observations})
    roles, evidence = defaultdict(dict), {}
    rows = list(names._caption_names(hits, targets, roles, role_evidence=evidence))
    assert {(row["name"], row["person"]) for row in rows} == {("Tian Li Wen", "Person A")}
    assert list(roles["Person A"].values()) == [primary, alternate]
    assert evidence["Person A"]["spelling"] == [{
        "from": f"Tile 4 {primary}", "to": primary, "evidence": "OCR frame consensus",
    }]


def test_compact_repeated_logo_cluster_does_not_supply_roles():
    hits = [h for stamp in (1, 2) for h in (
        hit("MAYA LIM", stamp), hit("Director", stamp, y=391),
        hit("QV", stamp, x=130, y=412, width=27),
        hit("web", stamp, x=158, y=412, width=28),
    )]
    observations = [face(1), face(2)]
    roles = defaultdict(dict)
    list(names._caption_names(hits, names._caption_targets(observations, {"A": observations}), roles))
    assert list(roles["A"].values()) == ["Director"]


@pytest.mark.parametrize(("second_vector", "second_count", "accept"), [
    ((0.3, 0.954), 7, True),
    ((0.98, 0.199), 7, False),
    ((0.3, 0.954), 4, False),
    ((0.3, 0.954), 5, False),
])
def test_caption_seed_split_is_deterministic_and_guards_small_parts(
    second_vector, second_count, accept, tmp_path,
):
    first_count = 60 if second_count == 5 else 12
    crop = np.full((90, 80, 3), 120, dtype=np.uint8)
    observations = [face(stamp, crop=crop) if stamp < first_count
                    else face(stamp, second_vector, crop=crop)
                    for stamp in range(first_count + second_count)]
    hits = [
        h for stamp, name in ((1, "MAYA LIM"), (2, "MAYA LIM"),
                             (first_count, "COL ARJUN RAO"), (first_count + 1, "COL ARJUN RAO"))
        for h in (hit(name, stamp), hit("Director", stamp, y=391))
    ]

    def run(hits):
        people = [{"label": "Person A"}]
        detections = {"Person A": observations}
        diagnostics = names.split_caption_faces(hits, observations, detections, people, 100, tmp_path)
        rows = names._caption_names(hits, names._caption_targets(observations, detections),
                                    defaultdict(dict))
        return diagnostics, people, {(row["name"], row["person"]) for row in rows}

    results, people, captions = run(hits)
    assert run(list(reversed(hits))) == (results, people, captions)
    diagnostic, = results
    assert diagnostic["seed_distance"] == pytest.approx(1 - second_vector[0], abs=0.001)
    if accept:
        assert [person["count"] for person in people] == [first_count, second_count]
        assert (tmp_path / "person-b.jpg").is_file()
        assert people[1]["thumbnail_sample"][0] >= first_count
        assert captions == {("Maya Lim", "Person A"), ("COL Arjun Rao", "Person B")}
    else:
        assert not diagnostic["parts"]
        assert captions == {("Maya Lim", None if second_count == 7 else "Person A"),
                            ("COL Arjun Rao", None)}


@pytest.mark.parametrize("intro", ["Mya Lim reports.", "QVN's Mya Lim reports."])
def test_news_cues_link_reporter_and_correct_names_only(intro):
    signoff = "That's the latest. Mya Lim, QVN, Valdrel City."
    transcript = [
        {"speaker": "Speaker 1", "start": 0, "end": 5, "text": intro},
        {"speaker": "Speaker 2", "start": 5, "end": 22, "text": signoff},
        {"speaker": "Speaker 2", "start": 22, "end": 25, "text": "The report mentioned Mya Lim."},
    ]
    hits = [hit("MAYA LIM", stamp) for stamp in (8, 10, 42, 44)]
    observations = [face(stamp) for stamp in (8, 10, 42, 44)]
    detections = {"Person A": observations}
    speakers = [{"speaker": f"Speaker {i}"} for i in (1, 2)]
    events, intros, signoffs = names.caption_link_evidence(hits, observations, detections, transcript, speakers, 48)
    assert not intros
    assert signoffs == {("Speaker 2", "Person A")}
    links = link_speakers(transcript, speakers, detections, duration=48,
                          caption_events=events, intro_matches=intros, signoff_matches=signoffs)
    assert links[1]["status"] != "linked" and not links[1]["signals"]["intro_match"]
    people = [{"label": "Person A", "thumbnail": None, "appearances": [8, 10, 42, 44],
               "first_seen": 8, "count": 4}]
    brief = {
        "transcript": transcript, "speakers": speakers, "people": people, "links": links,
        "cards": deepcopy(speakers), "duration": 48, "source": {}, "ocr_hits": hits,
    }
    names.apply_names(brief, observations, detections)
    merge_linked_identities(people, brief["cards"], links)
    assert [row["inferred_role"] for row in brief["cards"]] == ["Presenter", "Reporter"]
    assert brief["cards"][1]["role_evidence"]["quote"] == signoff
    assert transcript[0]["text"] == intro.replace("Mya Lim", "Maya Lim")
    assert transcript[1]["text_original"] == signoff
    assert transcript[1]["text"] == signoff.replace("Mya Lim", "Maya Lim")
    assert transcript[2]["text_original"] == "The report mentioned Mya Lim."
    assert transcript[2]["text"] == "The report mentioned Maya Lim."
    details = list(_gallery_details(_people_seen(brief)[0]))
    assert all("Reporter (inferred)" not in detail for detail in details)
    assert brief["cards"][1]["role"] == "Reporter (inferred)"
    original = deepcopy(transcript)
    names.apply_names(brief, observations, detections)
    assert transcript == original


def test_repeated_role_prefix_is_preserved_without_a_clean_read():
    role = "Programme Director, Harbour Expo 2030"
    reads = [hit(f"Panel 7 {role}", stamp, y=391) for stamp in (1, 2, 3)]
    roles, _, changes = names._role_consensus(reads, None)
    assert list(roles.values()) == [f"Panel 7 {role}"]
    assert changes == []


def test_overlap_with_caption_is_required_for_reporter_intro_evidence():
    transcript = [
        {"speaker": "Speaker 1", "start": 0, "end": 10, "text": "The meeting has begun."},
        {"speaker": "Speaker 2", "start": 5, "end": 10, "text": "Maya Lim, QVN, Valdrel City."},
    ]
    captions = [
        names._record("MAYA LIM", "caption", {"timestamp": stamp}, 0.9, person="Person A")
        for stamp in (6, 7)
    ]
    assert names._news_roles(transcript, captions) == (set(), [])


def test_assigns_two_shot_captions_only_with_positive_voice_evidence():
    left = ((100, 20, 100, 100), {"A"})
    right = ((220, 20, 100, 100), {"B"})
    hits = [
        h for stamp, name in ((1, "MAYA LIM"), (4, "MAYA LIM"), (7, "LENA FISCHER"))
        for h in (hit(name, stamp), hit("Director", stamp, y=391))
    ]
    targets = {stamp: [left, right] for stamp in (1, 4, 7)}
    turns = [{"start": 1, "end": 3, "speaker": "S1"}]
    links = [{"status": "linked", "speaker": "S1", "person": "B"}]
    rows = list(names._caption_names(hits, targets, defaultdict(dict), transcript=turns, links=links))
    assert [(row["name"], row["person"]) for row in rows] == [
        ("Maya Lim", "B"), ("Maya Lim", None), ("Lena Fischer", None),
    ]
    rows = list(names._caption_names(hits, targets, defaultdict(dict), transcript=turns,
                                    links=[{**links[0], "status": "possible"}]))
    assert all(row["person"] is None for row in rows)


def test_dominant_face_wins_over_a_small_remote_tile():
    stamp = 5
    main = Detection(stamp, None, None, (280, 20, 160, 150), None)
    tile = Detection(stamp, None, None, (100, 20, 45, 45), None)
    targets = names._caption_targets([main, tile], {"A": [main], "B": [tile]})
    row, = names._caption_names([hit("MAYA LIM", stamp), hit("Director", stamp, y=391)],
                                targets, defaultdict(dict))
    assert row["person"] == "A"


def test_persistent_brand_and_social_graphics_never_supply_names_or_roles():
    stamps = range(0, 30, 3)
    hits = [hit(text, stamp, y=412) for stamp, text in zip(
        stamps, ["HARBOUR SIGNAL", "HARBOURSIGNAL", "HARBOURSIGMAL"] * 4
    )]
    hits += [h for stamp in (3, 6, 9) for h in (
        hit("MAYA LIM", stamp), hit("Technology Correspondent", stamp, y=391),
        hit("#HarbourUpdates", stamp),
        hit("@example", stamp, y=391), hit("North Region Technology Correspondent", stamp, x=410),
    )]
    observations = [face(stamp) for stamp in stamps]
    roles = defaultdict(dict)
    rows = list(names._caption_names(
        hits, names._caption_targets(observations, {"A": observations}), roles, duration=30,
    ))
    assert {(row["name"], row["person"]) for row in rows} == {("Maya Lim", "A")}
    assert list(roles["A"].values()) == ["Technology Correspondent"]


def test_one_ocr_edit_in_a_role_keeps_the_name_and_corrects_the_role():
    caption = "North Region Technology Correspondenl"
    hits = [hit("MAYA LIM", 1), hit(caption, 1, y=391, width=360)]
    roles, evidence = defaultdict(dict), {}
    row, = names._caption_names(hits, {1: [((300, 20, 80, 90), {"A"})]},
                                roles, role_evidence=evidence)
    assert row["name"] == "Maya Lim" and row["person"] == "A"
    assert list(roles["A"].values()) == ["North Region Technology Correspondent"]
    assert evidence["A"]["caption_role_ocr"] == [caption]


@pytest.mark.parametrize("label,role", [
    ("Neris Velan | rédactrice en chef", "rédactrice en chef"),
    ("Neris Velan · 司会者", "司会者"),
])
def test_inline_role_with_an_explicit_divider(label, role):
    roles = defaultdict(dict)
    row, = names._caption_names([hit(label, 1)], {1: [((300, 20, 80, 90), {"A"})]}, roles)
    assert row["name"] == "Neris Velan"
    assert roles["A"] == {role: role}


def test_short_lowercase_role_above_name_is_preserved():
    hits = [hit("rédactrice", 1, y=349), hit("NERIS VELAN", 1)]
    roles = defaultdict(dict)
    row, = names._caption_names(hits, {1: [((300, 20, 80, 90), {"A"})]}, roles)
    assert row["person"] == "A"
    assert list(roles["A"].values()) == ["rédactrice"]


def test_document_overlay_keeps_person_text_without_naming_the_visible_face():
    hits = [h for stamp in (1, 2) for h in (
        hit("NERIS VELAN", stamp, y=320),
        hit("Editor", stamp, y=341),
        hit("The application is open until Tuesday.", stamp, y=362),
        hit("Review the instructions before submitting.", stamp, y=383),
    )]
    targets = {stamp: [((300, 20, 80, 90), {"A"})] for stamp in (1, 2)}
    rows = list(names._caption_names(hits, targets, defaultdict(dict)))
    assert {(row["name"], row["person"]) for row in rows} == {("Neris Velan", None)}


@pytest.mark.parametrize("prefix", ["Report", "Bericht", "Reportage", "Informa"])
def test_broadcast_credit_names_a_corroborated_voice_without_naming_a_face(prefix):
    hits = [hit(f"{prefix}: Lina Vedran", stamp) for stamp in (2, 3)]
    turns = [{"start": 1, "end": 5, "speaker": "S1"}]
    targets = {stamp: [((300, 20, 80, 90), set())] for stamp in (2, 3)}
    rows = list(names._caption_names(hits, targets, defaultdict(dict), duration=8, transcript=turns))
    assert {(row["name"], row["speaker"], row["person"]) for row in rows} == {("Lina Vedran", "S1", None)}
    assert all(row["evidence"]["credit_role"] == "Reporter" for row in rows)


def test_department_card_can_name_voice_before_tracking_but_skewed_text_cannot():
    hits = [h for stamp in (4, 5) for h in
            (hit("LINA VEDRAN", stamp), hit("Operations Director", stamp, y=391))]
    turns = [{"start": 2, "end": 7, "speaker": "S1"}]
    rows = list(names._caption_names(hits, {}, defaultdict(dict), duration=8, transcript=turns))
    assert {(row["speaker"], row["person"]) for row in rows} == {("S1", None)}

    for row in hits[::2]:
        row["box"][1][1] += 9
        row["box"][2][1] += 9
    rows = list(names._caption_names(hits, {}, defaultdict(dict), duration=8, transcript=turns))
    assert rows and all(row["speaker"] is None for row in rows)
