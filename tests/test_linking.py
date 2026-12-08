import json

import numpy as np
import pytest

from vib import cli
from vib.linking import link_speakers, mouth_motion
from vib.visual import Detection, load_observations


def test_noise_is_unlinked_and_sampled_permutations_are_deterministic():
    rng = np.random.default_rng(32)
    detections = [
        Detection(index / 4, None, None, (), rng.random((16, 24)))
        for index in range(601)
    ]
    transcript = [{"start": 0, "end": 75, "speaker": "Speaker 1"}]
    speakers = [{"speaker": "Speaker 1"}]
    people = {"Person A": detections}
    links = link_speakers(transcript, speakers, people)
    assert links == link_speakers(transcript, speakers, people)
    link, = links
    evidence = link["candidates"]["Person A"]
    assert link["status"] == "unlinked" and link["person"] is None
    assert evidence["sample_count"] == 600
    assert abs(evidence["correlation"]) < 0.1
    assert evidence["p_value"] > 0.05


def test_reference_motion_is_subtracted_and_profile_variance_contributes():
    flat = np.full((16, 24), 0.5)
    stripe = flat.copy()
    stripe[7:9] = 0.1
    frames = [flat] * 3 + [stripe] * 3
    rows = [Detection(index / 4, None, None, (), patch, reference=patch)
            for index, patch in enumerate(frames)]
    activity = [value for _, _, value in mouth_motion(rows)]
    assert activity[0] == activity[1]
    assert activity[2] == activity[3] == activity[4] > activity[1]
    rows = [Detection(index / 4, None, None, (), flat + index / 10, reference=flat + index / 10)
            for index in range(5)]
    assert all(value == 0 for _, _, value in mouth_motion(rows))


@pytest.mark.parametrize("keep_voices", [True, False])
def test_relink_round_trip(synthetic_media, fake_whisper, fake_faces, tmp_path, monkeypatch, keep_voices):
    monkeypatch.delenv("VIB_LLM_API_KEY", raising=False)
    clip, _ = synthetic_media
    detector, embedder = fake_faces
    brief = cli.analyze(str(clip), tmp_path, speakers=1, model_factory=fake_whisper,
                        detector=detector, embedder=embedder,
                        speaker_embedder=lambda audio: np.array([1, 0]))
    voices = tmp_path / "voices.npz"
    assert voices.stat().st_mode & 0o777 == 0o600
    if not keep_voices:
        voices.unlink()
    monkeypatch.setattr(cli, "split_mixed_speakers", lambda *args, **kwargs: pytest.fail("repeated split"))
    archive = tmp_path / "observations.npz"
    rows, minimum = load_observations(archive)
    assert minimum == 3 and rows and all(row.crop is None for row in rows)
    assert brief["people"][0]["appearances"][:4] == pytest.approx([0, 0.3, 0.5, 0.8])
    monkeypatch.setattr(cli, "analyze_visual", lambda *args, **kwargs: pytest.fail("relink must not decode video"))
    assert cli.main(["relink", str(tmp_path)]) == 0
    replay = json.loads((tmp_path / "brief.json").read_text(encoding="utf-8"))
    for key in ("people", "links", "transcript", "cards", "moments", "summary"):
        assert replay[key] == brief[key]


def test_other_speakers_comparison_excludes_silence_and_overlap():
    transcript = [
        {"speaker": "Speaker 1", "start": 0, "end": 5},
        {"speaker": "Speaker 2", "start": 4, "end": 9},
    ]
    rows = [Detection(index / 4, None, None, (), np.full((16, 24), index % 2))
            for index in range(49)]
    links = link_speakers(transcript, [{"speaker": r["speaker"]} for r in transcript], {"A": rows})
    assert all(link["overlap_seconds"] == link["baseline_seconds"] == 4 for link in links)
    assert all(link["sample_count"] == 32 and link["status"] == "unlinked" for link in links)


def _turn(speaker, start, end):
    return {"speaker": speaker, "start": start, "end": end}


def _face_run(start, end, interval=0.5, size=100, x=0):
    return [Detection(stamp, None, None, (x, 0, size, size), None)
            for stamp in np.arange(start, end, interval)]


def _link_turns(turns, faces, **kwargs):
    speakers = [{"speaker": speaker} for speaker in dict.fromkeys(turn["speaker"] for turn in turns)]
    return link_speakers(turns, speakers, faces, **kwargs)


@pytest.mark.parametrize("interval", [0.25, 0.5])
def test_montage_ignores_background_and_never_fills_gaps(interval):
    turns = [_turn("Host", 0, 60), _turn("Guest", 60, 100)]
    faces = {"Host face": _face_run(0, 21, interval),
             "Guest face": _face_run(60, 75, interval),
             "Background": _face_run(21, 30, interval, size=15)}
    host, guest = _link_turns(turns, faces)
    assert host["person"] == "Host face" and guest["person"] == "Guest face"
    assert host["method"] == ["on_screen"]
    assert host["signals"]["coverage"] == pytest.approx(0.35)
    assert host["signals"]["presence"] == 1
    assert host["signals"]["lift"] == pytest.approx(100 / 21)
    assert host["candidates"]["Background"]["signals"]["dominant_seconds"] == 0


def test_alternating_visible_speakers_link_deterministically_without_mouth_motion():
    turns = [_turn("S1", 0, 12), _turn("S2", 12, 24)]
    faces = {"A": _face_run(0, 12), "B": _face_run(12, 24)}
    links = _link_turns(turns, faces)
    assert [link["person"] for link in links] == ["A", "B"]
    assert all(link["method"] == ["on_screen"] for link in links)
    assert _link_turns(turns, {p: rows[::-1] for p, rows in reversed(list(faces.items()))}) == links


def test_equal_face_and_speaker_candidates_are_left_unlinked():
    turns = [_turn("S1", 0, 24), _turn("S2", 24, 36)]
    faces = {"A": _face_run(0, 12), "B": _face_run(12, 24), "C": _face_run(24, 36)}
    first, second = _link_turns(turns, faces)
    assert first["person"] is None and first["face_margin"] == 0
    assert first["reason"] == "ambiguous face or speaker"
    assert second["person"] == "C"
    # Two voices matching the same lower-third face equally cannot both claim it.
    turns = [_turn("S1", 0, 12), _turn("S2", 12, 24)]
    links = _link_turns(turns, {"A": []}, caption_events=[("A", 0, 3), ("A", 12, 15)])
    assert all(link["person"] is None and link["speaker_margin"] == 0 for link in links)


def test_caption_near_turn_start_beats_host_voiceover():
    turns = [_turn("Host", 0, 20), _turn("Guest", 20, 35)]
    faces = {"Guest face": _face_run(5, 10)}
    host, guest = _link_turns(turns, faces, caption_events=[
        ("Guest face", 6, 10), ("Guest face", 20.5, 24)])
    assert guest["status"] == "possible" and guest["possible_person"] == "Guest face"
    assert guest["person"] is None and guest["method"] == ["caption"]
    assert host["person"] is None
    assert host["candidates"]["Guest face"]["confidence"] < guest["confidence"]
    host, guest = _link_turns(turns, faces, caption_events=[("Guest face", 17, 21)])
    assert all(link["person"] is None for link in (host, guest))
    assert guest["signals"]["caption_seconds"] == 0


def test_clear_link_frees_a_corroborated_second_choice():
    turns = [_turn("S1", 0, 24), _turn("S2", 24, 36)]
    faces = {"A": _face_run(0, 12), "B": _face_run(12, 24) + _face_run(24, 36)}
    first, second = _link_turns(turns, faces, intro_matches=[("S2", "B")])
    assert second["person"] == "B"
    assert first["person"] == "A" and first["method"] == ["on_screen"]
    assert first["face_margin"] >= .1


def test_similar_size_faces_do_not_corroborate_a_caption_by_presence_alone():
    turns = [_turn("S1", 0, 12)]
    faces = {"A": _face_run(0, 12), "B": _face_run(0, 12, x=200)}
    link, = _link_turns(turns, faces, caption_events=[("A", 0, 3)])
    assert link["method"] == ["caption"] and link["status"] == "possible"


def test_short_speech_is_rejected_even_with_strong_presence():
    turns = [_turn("Short", 0, 9), _turn("Long", 9, 30)]
    faces = {"A": _face_run(0, 9), "B": _face_run(9, 30)}
    short, long = _link_turns(turns, faces)
    assert short["confidence"] > 0.5
    assert short["reason"] == "too little speech" and short["person"] is None
    assert long["person"] == "B"


def test_short_visible_captioned_turn_can_link_but_brief_cutaway_cannot():
    turns = [_turn("S1", 0, 60), _turn("S2", 60, 66)]
    faces = {"A": _face_run(20, 30), "B": _face_run(60, 66)}
    first, second = _link_turns(turns, faces, caption_events=[("A", 20, 23), ("B", 60, 63)])
    assert first["person"] is None
    assert second["person"] == "B"
    assert second["method"] == ["on_screen", "caption"]


def test_signoff_is_additional_evidence_only_for_visually_supported_pair():
    turns = [_turn("S1", 0, 12), _turn("S2", 12, 24)]
    faces = {"A": _face_run(0, 12), "B": []}
    first, second = _link_turns(turns, faces, signoff_matches=[("S1", "A"), ("S2", "B")])
    assert first["method"] == ["on_screen", "sign_off"]
    assert not first["signals"]["intro_match"]
    assert "sign_off" not in second["method"]
