import os
import stat
from types import SimpleNamespace

import numpy as np
import pytest

from vib.linking import link_speakers
from vib.speaker_split import _anchors, split_mixed_speakers, validate_speaker_clusters
from vib.speakers import SAMPLE_RATE, diarize, load_voices, save_voices


def example(lengths=(6, 6, 6, 7, 7, 7), *, unanchored=False):
    transcript, windows, vectors = [], [], []
    detections = {"Person A": [], "Person B": []}
    start = 0
    for i, length in enumerate(lengths):
        person = "Person A" if i < 3 else "Person B"
        end = start + length
        transcript.append(dict(start=start, end=end, speaker="Speaker 1", text="One line."))
        for stamp in range(start, end):
            windows.append((stamp * SAMPLE_RATE, (stamp + 1) * SAMPLE_RATE))
            vector = [1, 0] if i < 3 else [0, 1]
            if unanchored and i == 7:
                vector = [1, 1]
            vectors.append(vector)
        if not unanchored or i < 6:
            detections[person].extend(SimpleNamespace(stamp=stamp, bbox=(0, 0, 50, 50), mouth=None)
                                      for stamp in np.arange(start, end, 0.25))
        start = end
    return transcript, [{"speaker": "Speaker 1", "speaking_time": start}], windows, np.array(vectors), detections


def split(data):
    return split_mixed_speakers(*data, duration=data[0][-1]["end"])


def test_split_relabels_and_links_both_parts():
    data = example()
    transcript, speakers, note, diagnostics = split(data)
    assert [row["speaker"] for row in transcript] == ["Speaker 2"] * 3 + ["Speaker 1"] * 3
    assert speakers == [{"speaker": "Speaker 2", "speaking_time": 18},
                        {"speaker": "Speaker 1", "speaking_time": 21}]
    assert "Speaker 1 was split into Speaker 1 and Speaker 2" in note
    assert diagnostics[0]["seed_distance"] == pytest.approx(1)
    assert diagnostics[0]["silhouette"] == pytest.approx(1)
    assert diagnostics[0]["selected"]
    assert split(data) == (transcript, speakers, note, diagnostics)
    assert {row["speaker"] for row in data[0]} == {"Speaker 1"}
    links = link_speakers(transcript, speakers, data[-1], duration=39,
                          caption_events=[("Person A", 6, 8), ("Person B", 18, 20)])
    assert [(link["speaker"], link["person"]) for link in links] == [
        ("Speaker 2", "Person A"), ("Speaker 1", "Person B")]
    assert all("caption" in link["method"] for link in links)


@pytest.mark.parametrize("case", ["single anchor", "tiny speaker", "short anchor", "same voice", "small part", "weak silhouette"])
def test_split_abstains(case):
    lengths = {"tiny speaker": (4, 4, 4, 4, 4, 4), "short anchor": (4, 4, 4, 8, 8, 8),
               "small part": (80, 80, 80, 5, 5, 5)}
    data = example(lengths.get(case, (6, 6, 6, 7, 7, 7)))
    if case == "single anchor":
        data[-1].pop("Person B")
    elif case == "same voice":
        data[3][:] = [1, 0]
    elif case == "weak silhouette":
        width = len(data[2])
        data = (*data[:3], np.column_stack((data[3] * 0.1, np.eye(width))), data[-1])
    transcript, speakers, note, diagnostics = split(data)
    assert transcript is data[0]
    assert speakers is data[1]
    reasons = {"same voice": "seed centroids too close", "small part": "a proposed part was too small",
               "weak silhouette": "weak voice separation"}
    if case in reasons:
        assert reasons[case] in note
        assert diagnostics[0]["reason"] == reasons[case]
    else:
        assert note is None


def test_unanchored_and_ambiguous_windows():
    data = example((6, 6, 6, 7, 7, 7, 4, 4), unanchored=True)
    data[3][39:43] = [1, 0]
    transcript, _, _, _ = split(data)
    assert transcript[-2]["speaker"] == transcript[0]["speaker"]
    assert transcript[-1]["speaker"] == transcript[3]["speaker"]


def test_caption_anchor_requires_overlap_and_no_competing_turn():
    data = example()
    spans, _, _, _, faces = data
    caption = [("Person B", 6.5, 8)]
    anchors = _anchors(spans, faces, None, 39, caption)
    assert anchors[:3] == ["Person A", "Person B", "Person A"]
    overlapping = dict(start=6.5, end=8, speaker="Speaker 2")
    assert _anchors([*spans, overlapping], faces, None, 39, caption)[1] == "Person A"


def test_diarize_hook_and_private_archive(tmp_path):
    transcript = [dict(start=0, end=3, text="A line.")]
    samples = np.ones(3 * SAMPLE_RATE, dtype=np.float32)

    def embed(_):
        return [3, 4]

    expected = diarize(transcript, samples, embedder=embed, count=1)
    sink = {}
    assert diarize(transcript, samples, embedder=embed, count=1, window_sink=sink) == expected
    assert sink["windows"][0] == (0, 24000)
    assert len(sink["windows"]) == len(sink["vectors"])
    path = tmp_path / "voices.npz"
    path.touch(mode=0o644)
    save_voices(path, **sink)
    if os.name != "nt":  # Windows has no Unix permission bits
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for field, values in load_voices(path).items():
        np.testing.assert_array_equal(values, sink[field])
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("distinct", [True, False])
def test_three_parts_require_pairwise_voice_separation(distinct):
    transcript, speakers, windows, vectors, detections = example((6,) * 9)
    detections["Person B"], detections["Person C"] = (
        [row for row in detections["Person B"] if row.stamp < 36],
        [row for row in detections["Person B"] if row.stamp >= 36],
    )
    vectors = np.column_stack((vectors, np.zeros(len(vectors))))
    if distinct:
        vectors[36:] = (0, 0, 1)
    _, rows, _, diagnostics = split((transcript, speakers, windows, vectors, detections))
    assert len(rows) == (3 if distinct else 2)
    assert len(next(row for row in diagnostics if row["selected"])["anchors"]) == len(rows)
    if not distinct:
        assert diagnostics[0]["reason"] == "seed centroids too close"


def test_validation_combines_overlapping_fragments_and_keeps_short_distinct_voices():
    voices = [[1, 0, 0], [1, .03, 0], [1, -.03, 0], [0, 0, 1], [1, 0, 0]]
    transcript, speakers, windows, vectors = [], [], [], []
    for index, voice in enumerate(voices):
        label = f"Speaker {index + 1}"
        start = index * 8
        transcript.append(dict(start=start, end=start + 4, speaker=label))
        speakers.append(dict(speaker=label, speaking_time=4))
        for second in range(start, start + 4):
            windows.append((second * SAMPLE_RATE, (second + 1) * SAMPLE_RATE))
            vectors.append(np.array(voice) + [0, .2 * (-1) ** second, 0])

    rows, note = validate_speaker_clusters(
        transcript, speakers, windows, vectors, {}, duration=36,
        caption_events=[("A", 0, 4), ("B", 32, 36)],
    )
    assert note
    assert [row["speaking_time"] for row in rows] == [12, 4, 4]
    assert len({row["speaker"] for row in transcript}) == 3
