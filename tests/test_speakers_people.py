from types import SimpleNamespace

import numpy as np
import pytest

from vib import cli, entities, speakers, visual
from vib.linking import link_speakers, mouth_motion
from vib.people import build_cards
from vib.summarize import summarize


def span(start, end, english="", speaker=None):
    return {"start": start, "end": end, "text": "Source text.", "english": english, "speaker": speaker}


def test_diarization_first_appearance_nearest_short_span_and_count():
    audio = np.repeat(np.array([1, 1, 1, 2, 2, 2, 3, 3, 3], dtype=np.float32), 16000)
    spans = [span(6, 9), span(0, 0.4), span(1.5, 3), span(3, 6)]

    def embed(samples):
        assert samples.dtype == np.float32 and samples.ndim == 1 and len(samples) >= 12800
        return [[1, 0, 0], [0, 1, 0], [0.99, 0, 0.1]][int(samples[len(samples) // 2]) - 1]

    totals, note = speakers.diarize(spans, audio, embedder=embed, count=2)
    assert note is None
    assert [row["speaker"] for row in spans] == ["Speaker 1", "Speaker 1", "Speaker 1", "Speaker 2"]
    assert totals == [{"speaker": "Speaker 1", "speaking_time": 4.9},
                      {"speaker": "Speaker 2", "speaking_time": 3}]
    for options in ({"count": 1}, {"max_speakers": 1}):
        assert speakers.diarize(spans, audio, embedder=embed, **options)[0] == [
            {"speaker": "Speaker 1", "speaking_time": 7.9}
        ]
    inferred, note = speakers.diarize(spans, audio, embedder=embed)
    assert inferred == totals
    assert "too distant: Speaker 2" in note
    totals, note = speakers.diarize(spans, audio, embedder=embed, count=3, max_speakers=1)
    assert len(totals) == 3 and note is None


@pytest.mark.parametrize("outlier_lengths, options, keep_outlier", [
    ([1.125], {}, False),
    ([3.375], {}, False),
    ([1.5] * 4, {}, False),
    ([3.375], {"min_speaker_seconds": 3.375}, True),
    ([1.125], {"count": 3, "min_speaker_seconds": 10}, True),
])
def test_diarization_merges_tiny_clusters_into_nearest_speaker(outlier_lengths, options, keep_outlier):
    lengths = outlier_lengths + [10.5, 10.5]
    edges = np.cumsum([0] + lengths)
    spans = [span(start, end) for start, end in zip(edges, edges[1:])]
    voices = [0] * len(outlier_lengths) + [1, 2]
    audio = np.repeat(voices, [round(length * speakers.SAMPLE_RATE) for length in lengths])
    embeddings = [[0.8, 0.3, 2], [0, 1, 0], [1, 0, 0]]
    totals, note = speakers.diarize(spans, audio, embedder=lambda samples: embeddings[int(samples[len(samples) // 2])], **options)

    assert note is None
    assert [row["speaker"] for row in spans] == ["Speaker 1"] * len(outlier_lengths) + [
        "Speaker 2", "Speaker 3" if keep_outlier else "Speaker 1",
    ]
    assert [row["speaking_time"] for row in totals] == (
        [sum(outlier_lengths), 10.5, 10.5] if keep_outlier else [sum(outlier_lengths) + 10.5, 10.5]
    )


@pytest.mark.parametrize("duration, minority, vector, expected", [
    (150, 18, [0.65, 0.76], 2),
    (150, 12, [0.65, 0.76], 2),
    (150, 18, [0.99, 0.1], 1),
    (150, 9, [0.65, 0.76], 1),
    (90, 12, [0.65, 0.76], 1),
])
def test_diarization_rescue_is_conservative(duration, minority, vector, expected):
    boundary = duration - minority
    audio = np.repeat([0, 1], [boundary * speakers.SAMPLE_RATE, minority * speakers.SAMPLE_RATE])
    spans = [span(0, boundary), span(boundary, duration)]

    def embed(samples):
        return ([1, 0], vector)[int(samples[len(samples) // 2])]

    totals, note = speakers.diarize(spans, audio, embedder=embed)
    assert note is None
    assert [row["speaking_time"] for row in totals] == (
        [boundary, minority] if expected == 2 else [duration]
    )
    labels = [row["speaker"] for row in spans]
    shuffled = [row.copy() for row in reversed(spans)]
    assert speakers.diarize(shuffled, audio, embedder=embed) == (totals, note)
    assert [row["speaker"] for row in reversed(shuffled)] == labels
    assert speakers.diarize(spans, audio, embedder=embed, count=1)[0] == [
        {"speaker": "Speaker 1", "speaking_time": duration}
    ]


@pytest.mark.parametrize("intro_hints, vector, expected", [
    (True, [0.65, 0.76], 2),
    (False, [0.65, 0.76], 1),
    (True, [0.99, 0.1], 1),
])
def test_diarization_distinct_intros_support_a_small_separated_cluster(intro_hints, vector, expected):
    audio = np.repeat([1, 0], [9 * speakers.SAMPLE_RATE, 141 * speakers.SAMPLE_RATE])
    spans = [span(0, 9, "Je suis Vianne Van Veld."), span(9, 150, "My name is Karim Bensaid.")]

    def embed(samples):
        return ([1, 0], vector)[int(samples[len(samples) // 2])]

    totals, _ = speakers.diarize(spans, audio, embedder=embed, intro_hints=intro_hints)
    assert len(totals) == expected


def test_diarization_rescues_after_tiny_cluster_merge():
    audio = np.repeat([0, 1], [132 * speakers.SAMPLE_RATE, 18 * speakers.SAMPLE_RATE])
    spans = [span(0, 132), span(132, 150)]

    def embed(samples):
        return ([1, 0], [0.4, 0.9165])[int(samples[len(samples) // 2])]

    totals, note = speakers.diarize(spans, audio, embedder=embed, min_speaker_seconds=25)
    assert note is None
    assert totals == [{"speaker": "Speaker 1", "speaking_time": 132},
                      {"speaker": "Speaker 2", "speaking_time": 18}]


def test_diarization_windows_ignore_transcript_boundaries():
    audio = np.arange(4 * speakers.SAMPLE_RATE, dtype=np.float32)

    def windows(rows):
        seen = []

        def embed(samples):
            seen.append((samples[0], len(samples)))
            return [1, 0]

        assert speakers.diarize(rows, audio, embedder=embed)[0] == [
            {"speaker": "Speaker 1", "speaking_time": 3}
        ]
        return seen

    expected = [(0, 24000), (12000, 24000), (24000, 24000)]
    assert windows([span(0, 3)]) == windows([span(1, 3), span(0, 1)]) == expected


def test_consecutive_short_spans_can_supply_a_voice_window():
    spans = [span(0, 0.25), span(0.375, 0.625), span(0.75, 1)]
    sizes = []

    def embed(audio):
        sizes.append(len(audio))
        return [1, 0]

    result, note = speakers.diarize(spans, np.zeros(2 * speakers.SAMPLE_RATE), embedder=embed)
    assert sizes == [speakers.SAMPLE_RATE]
    assert result == [{"speaker": "Speaker 1", "speaking_time": 0.75}]
    assert note is None


def test_missing_speaker_dependencies_keeps_core_pipeline(synthetic_media, fake_whisper, tmp_path, monkeypatch):
    def missing():
        raise ImportError("speechbrain missing")

    monkeypatch.setattr(speakers, "load_embedder", missing)
    brief = cli.analyze(str(synthetic_media[0]), tmp_path, faces=False, model_factory=fake_whisper)
    assert brief["speakers"] is None and not brief["cards"] and not brief["links"]
    assert all(row["speaker"] is None for row in brief["transcript"])
    assert "Speaker diarization unavailable" in (tmp_path / "brief.md").read_text()
    monkeypatch.setattr(speakers, "load_embedder", lambda: pytest.fail("unexpected model load"))
    disabled = cli.analyze(str(synthetic_media[0]), tmp_path, faces=False, model_factory=fake_whisper,
                           no_speakers=True)
    assert disabled["speakers"] is None and "disabled" in disabled["speaker_note"]


def mouth_samples(active_start, active_end, strength=1.0, *, duration=10):
    value = 0.0
    rows = []
    for index in range(2 * duration + 1):
        stamp = index / 2
        if active_start < stamp <= active_end:
            value = strength - value
        rows.append(SimpleNamespace(stamp=stamp, mouth=np.full((2, 2), value)))
    return rows


def test_motion_links_one_to_one_with_evidence():
    transcript = [span(0, 10, speaker="Speaker 1"), span(10, 20, speaker="Speaker 2")]
    voices = [{"speaker": row["speaker"]} for row in transcript]
    faces = {"Person A": mouth_samples(0, 10, duration=20), "Person B": mouth_samples(10, 20, duration=20)}
    links = link_speakers(transcript, voices, faces)
    assert [link["person"] for link in links] == ["Person A", "Person B"]
    assert all(link["status"] == "linked" and 0.9 < link["confidence"] <= 1 for link in links)
    assert all(link["p_value"] <= 0.05 and link["correlation"] > 0.99 for link in links)
    assert all(link["overlap_seconds"] == 10 and link["motion_ratio"] > 1 for link in links)
    for link in links:
        evidence = link["candidates"][link["person"]]
        assert evidence["correlation"] == pytest.approx(1)
        assert evidence["p_value"] <= 0.05
        assert evidence["face_margin"] > 0.1 and evidence["speaker_margin"] > 0.1
    assert not mouth_motion([faces["Person A"][0], faces["Person A"][4]])
    assert link_speakers(transcript, voices, faces, threshold=1)[0]["status"] == "unlinked"


@pytest.mark.parametrize("faces", [
    {"Person A": mouth_samples(0, 10, 0.005, duration=20)},
    {"Person A": mouth_samples(0, 10, duration=20), "Person B": mouth_samples(0, 10, duration=20)},
    {"Person A": mouth_samples(0, 10, duration=20)[16:]},
    {"Person A": mouth_samples(0, 10, duration=20)[:21]},
])
def test_weak_ambiguous_or_insufficient_motion_stays_unlinked(faces):
    transcript = [span(0, 10, speaker="Speaker 1")]
    link, = link_speakers(transcript, [{"speaker": "Speaker 1"}], faces)
    assert link["status"] == "unlinked" and link["person"] is None


def test_mouth_patch_uses_mouth_landmarks_and_normalizes():
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    frame[24:35, 9:30] = 255
    detection = np.array([4, 4, 30, 34, 0, 0, 0, 0, 0, 0, 14, 29, 24, 29, 0.99])
    patch = visual.mouth_patch(frame, detection)
    assert patch.shape == (16, 24) and patch.dtype == np.float32
    assert 0.8 < patch.mean() <= 1
    detection[10:14] = 0
    assert visual.mouth_patch(frame, detection) is None


def test_brief_appearances_have_no_label_thumbnail_or_motion(tmp_path, synthetic_crop):
    observations = [
        visual.Detection(stamp, np.array(embedding), synthetic_crop, (0, 0, 12, 16), None)
        for stamp, embedding in [(0, [0, 1]), (0.5, [1, 0]), (1, [1, 0]), (1.5, [1, 0]), (2, [1, 0]), (2.5, [1, 0])]
    ]
    people, rows, brief = visual.cluster_appearances(observations, tmp_path)
    assert [person["label"] for person in people] == ["Person A"]
    assert list(rows) == ["Person A"] and len(rows["Person A"]) == 5
    assert brief == [{"count": 1, "timestamps": [0]}]
    assert [path.name for path in tmp_path.iterdir()] == ["person-a.jpg"]


def test_entities_fallback_filters_common_words_and_groups_dates(monkeypatch):
    def missing():
        raise OSError("model missing")

    monkeypatch.setattr(entities, "_load_nlp", missing)
    result = entities.extract_entities("Hello! Hi. So, why? Well, Yes. No. Maybe. Okay. Thanks. "
                                       "What happened? The Veldrin Station opened on Monday, May 3, 2021.")
    assert result["Other"] == ["Veldrin Station"]
    assert result["Dates"] == ["Monday", "May 3, 2021"]
    assert not result["Places"] and not result["People-names"]


def test_english_entities_role_claims_about_and_cards(monkeypatch):
    def nlp(text):
        assert "Source text" not in text
        examples = [("Rell", "PERSON"), ("Valdrel", "GPE"), ("Transit Board", "ORG"),
                    ("Monday", "DATE"), ("40%", "PERCENT")]
        return SimpleNamespace(ents=[SimpleNamespace(text=name, label_=label)
                                     for name, label in examples if name in text])

    monkeypatch.setattr(entities, "_load_nlp", lambda: nlp)
    spans = [
        span(0, 2, "What happened in Valdrel? Did Rell attend?", "Speaker 1"),
        span(2, 8, "I think the Transit Board cut costs by 40%. We met on Monday.", "Speaker 2"),
        span(8, 10, "The Transit Board oversees transit.", "Speaker 3"),
    ]
    voices = [{"speaker": row["speaker"], "speaking_time": row["end"] - row["start"]} for row in spans]
    links = link_speakers(spans, voices, {})
    links[1].update(person="Person A", status="linked", confidence=0.8)
    cards = build_cards(spans, voices, links, [{"label": "Person A", "thumbnail": "faces/person-a.jpg"}])
    asker, guest, participant = cards
    assert asker["assessment"] == "Participant." and len(asker["questions"]) == 2
    assert guest["assessment"] == participant["assessment"] == "Participant."
    assert guest["speaking_share"] == pytest.approx(0.6) and guest["thumbnail"] == "faces/person-a.jpg"
    assert guest["claims"][0]["start"] == 2 and "40%" in guest["claims"][0]["text"]
    assert guest["main_points"][0]["start"] == 2 and not asker["claims"]
    assert guest["entities"]["Dates"] == ["Monday"] and not guest["entities"]["Places"]
    summary = summarize(spans, 3)
    assert "Transit Board" in summary["topic"] and "3 speakers" in summary["about"]
    assert summary["entities"] == {"People-names": ["Rell"], "Places": ["Valdrel"],
                                   "Organisations": ["Transit Board"], "Dates": ["Monday"], "Other": ["40%"]}


def test_visual_observations_drive_links_and_keep_brief_groups_separate(tmp_path, monkeypatch):
    frames = []
    for index, (first, second) in enumerate(zip(mouth_samples(0, 10, duration=20), mouth_samples(10, 20, duration=20))):
        frame = np.zeros((40, 120, 3), dtype=np.uint8)
        frame[24:35, 9:30] = first.mouth[0, 0] * 255
        frame[24:35, 49:70] = second.mouth[0, 0] * 255
        frame[0, 0] = index
        frames.append(frame)

    def keyframes(media, interval, scenes):
        assert not scenes
        assert interval in {0.5, 5}
        for index, frame in enumerate(frames):
            if index % int(interval * 2) == 0:
                yield index / 2, frame

    class Detector:
        def setInputSize(self, size):
            assert size == (120, 40)

        def detect(self, frame):
            row = np.array([4, 4, 30, 34, 0, 0, 0, 0, 0, 0, 14, 29, 24, 29, 0.99])
            other = row.copy()
            other[[0, 10, 12]] += 40
            brief = other.copy()
            brief[[0, 10, 12]] += 40
            return 1, [row, other, brief] if frame[0, 0, 0] == 1 else [row, other]

    class Embedder:
        def alignCrop(self, frame, face):
            return int(face[0]) // 40

        def feature(self, index):
            return np.eye(3)[index]

    monkeypatch.setattr(visual, "keyframes", keyframes)
    observations_path = tmp_path / "observations.npz"
    moments, faces, detections, brief = visual.analyze_visual(
        tmp_path / "synthetic.mp4", tmp_path / "faces", detector=Detector(), embedder=Embedder(),
        speech=True, duration=20, face_fps=2, observations_path=observations_path,
    )
    assert [moment["start"] for moment in moments] == [0, 5, 10, 15, 20]
    assert list(detections) == ["Person A", "Person B"]
    assert brief == [{"count": 1, "timestamps": [0.5]}]
    assert detections["Person B"][0].bbox == (44, 4, 30, 34)
    assert detections["Person B"][0].mouth.shape == (16, 24)
    transcript = [span(0, 10, speaker="Speaker 1"), span(10, 20, speaker="Speaker 2")]
    voices = [{"speaker": row["speaker"], "speaking_time": 10} for row in transcript]
    links = link_speakers(transcript, voices, detections)
    assert [link["person"] for link in links] == ["Person A", "Person B"]
    observations, minimum = visual.load_observations(observations_path)
    _, replay, _ = visual.cluster_appearances(observations, tmp_path / "faces", minimum)
    assert link_speakers(transcript, voices, replay) == links
    cards = build_cards(transcript, voices, links, faces)
    assert [card["thumbnail"] for card in cards] == ["faces/person-a.jpg", "faces/person-b.jpg"]


def test_overlapping_speakers_cannot_both_claim_one_face():
    transcript = [span(0, 10, speaker="Speaker 1"), span(0, 10, speaker="Speaker 2")]
    voices = [{"speaker": row["speaker"]} for row in transcript]
    links = link_speakers(transcript, voices, {"Person A": mouth_samples(0, 10, duration=20)})
    assert all(link["status"] == "unlinked" and link["reason"] == "ambiguous face or speaker"
               and link["speaker_margin"] == 0 for link in links)


@pytest.mark.parametrize("tiny_vectors, seconds, anchor_seconds, expected", [
    ([[0, 1, 0]], 4, 200, {1: 0}),
    ([[0, 1, 0]], 10, 200, {}),
    ([[0, 1, 0]], 8, 100, {}),
    ([[0, 0, 1]], 4, 200, {}),
    ([[0, 1, 0], [0, 0, 1]], 4, 200, {}),
])
def test_tiny_cluster_exemplars_require_every_window_to_match(tiny_vectors, seconds, anchor_seconds, expected):
    anchors = [[1, 0, 0]] * 4 + [[0.6, 0.8, 0]]
    groups = [0] * len(anchors) + [1] * len(tiny_vectors)
    durations = [anchor_seconds / len(anchors)] * len(anchors) + [seconds / len(tiny_vectors)] * len(tiny_vectors)
    vectors = {i: np.array(vector) for i, vector in enumerate(anchors + tiny_vectors)}
    merges, retained = speakers._speaker_merges(groups, durations, vectors, 10, 0.7)
    assert merges == expected
    assert retained == ([] if expected else [1])

def test_host_selection_uses_question_counts_instead_of_speaker_question_ratio():
    spans = [span(i * 10, i * 10 + 5, "How does this study measure freshness.", "Speaker 2")
             for i in range(12)]
    spans.extend([span(7, 9, "I observed the whole procedure.", "Speaker 4"),
                  span(93, 94, "The fruit was cut immediately before serving.", "Speaker 1")])
    spans.sort(key=lambda item: item["start"])
    voices = [{"speaker": f"Speaker {i}", "speaking_time": seconds}
              for i, seconds in [(1, 40), (2, 60), (4, 2)]]
    cards = build_cards(spans, voices, link_speakers(spans, voices, {}), [])
    guest, host, tiny = cards
    assert host["assessment"].startswith("Host/Narrator")
    assert len(host["questions"]) == 12
    assert guest["assessment"] == "Guest/Interviewee (inferred)."
    assert tiny["assessment"] == "Guest/Interviewee (inferred)."


@pytest.mark.parametrize("narrates", [False, True])
def test_question_free_role_stays_unknown_even_with_dominant_speaker(narrates):
    spans = [span(0, 7, "The stall opened early this morning.", "Speaker 1"),
             span(7, 9, "Customers picked up their morning coffee.", "Speaker 2"),
             span(9, 12, "The team prepared the afternoon batch.",
                  "Speaker 1" if narrates else "Speaker 2")]
    voices = [{"speaker": "Speaker 1", "speaking_time": 10 if narrates else 7},
              {"speaker": "Speaker 2", "speaking_time": 2 if narrates else 5}]
    first, second = build_cards(spans, voices, link_speakers(spans, voices, {}), [])
    assert first["assessment"] == second["assessment"] == "Participant."


def test_window_rescue_survives_a_single_transcript_segment():
    audio = np.repeat([0, 1], [132 * speakers.SAMPLE_RATE, 18 * speakers.SAMPLE_RATE])
    rows = [span(0, 150)]
    totals, note = speakers.diarize(
        rows, audio, embedder=lambda samples: ([1, 0], [0.65, 0.76])[int(samples[len(samples) // 2])])
    assert len(totals) == 2 and 16 < totals[1]["speaking_time"] < 20
    assert "without a dominant transcript segment" in note


def test_intro_seeds_recover_two_voices_when_tree_isolates_an_outlier():
    matrix = np.array([[1, 0, 0]] * 70 + [[.7, .714, 0]] * 29 + [[0, 0, 1]])
    windows = [(i * speakers.SAMPLE_RATE, (i + 1) * speakers.SAMPLE_RATE) for i in range(len(matrix))]
    labels = np.zeros(len(matrix), dtype=int)
    assert speakers._rescue_labels(matrix, labels, windows, None) is None
    result = speakers._rescue_labels(matrix, labels, windows, (0, 70))
    assert list(result[:99]) == [0] * 70 + [1] * 29
    np.testing.assert_array_equal(result, speakers._rescue_labels(matrix, labels, windows, (0, 70)))


@pytest.mark.parametrize("options,expected", [({}, 7), ({"max_speakers": 6}, 6)])
def test_diarization_uses_acoustic_count_unless_a_cap_is_requested(options, expected):
    audio = np.repeat(np.arange(7), 3 * speakers.SAMPLE_RATE)
    spans = [span(i * 3, (i + 1) * 3) for i in range(7)]
    vectors = np.eye(7)

    def embed(samples):
        return vectors[int(samples[len(samples) // 2])]

    totals, _ = speakers.diarize(spans, audio, embedder=embed, **options)
    assert len(totals) == expected
