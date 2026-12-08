import json

import cv2
import numpy as np
import pytest

from tools import eval_score


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def person(name, role=None, *, aliases=(), role_aliases=(), times=(), captioned=True):
    return dict(name=name, aliases=list(aliases), role=role, role_aliases=list(role_aliases),
                captioned=captioned, caption_times=[], speaks=bool(times), speaking_times=list(times))


@pytest.fixture
def evaluation(tmp_path):
    videos = [
        dict(id="clip-a", split="dev", duration=20),
        dict(id="clip-b", split="heldout", duration=30),
        dict(id="clip-c", split="heldout", duration=12),
        dict(id="clip-d", split="dev", duration=12),
    ]
    write_json(tmp_path / "videos.json", {"videos": videos})
    for video, people, speaker_range in [
        (videos[0], [person("Maya Lim", "Field Reporter", times=[(0, 2), (1, 2)]),
                     person("Arjun Rao", "Director", role_aliases=["Team Lead"], times=[(6, 10)]),
                     person("Léna Fischer", aliases=["Lena Finch"], times=[(10, 12)])], [2, 4]),
        (videos[1], [person("Léna Fischer", "Research Director", aliases=["Lena Finch"]),
                     person("Nila Vale", captioned=False)], [3, 4]),
    ]:
        write_json(tmp_path / "labels" / f'{video["id"]}.json',
                   dict(id=video["id"], speaker_count=speaker_range[0], speaker_count_range=speaker_range,
                        people=people, other_names=["Dr. Ivo Dusk"], notes="Synthetic fixture"))

    thumbnail = "faces/person-a.jpg"
    gallery = [
        dict(label="Person A", name="MAYA LIM", role="Field Reporter (inferred)", thumbnail=thumbnail),
        dict(label="Person B", name="COL ARJUN RAO", role="Team Lead", thumbnail="faces/person-b.jpg"),
        dict(label="Person C"),
    ]
    write_json(tmp_path / "runs/clip-a/brief.json", dict(
        people_seen=gallery,
        people=[dict(label="Person A", name="Hidden Name")],
        cards=[dict(speaker="S1", name="maya lim", role="Field Reporter (inferred)",
                    names=[dict(name="Evidence Glitch"), dict(name="Ivo Dusk")]),
               dict(speaker="S2", name="COL ARJUN RAO"),
               dict(speaker="S4", name="Spurious Output")],
        names=[dict(name="OCR Noise", status="candidate"),
               dict(name="IVO DUSK", status="mentioned in the post"),
               dict(name="Evidence Glitch", status="assigned"),
               dict(name="Invisible Error", status="assigned")],
        speakers=[dict(speaker=speaker, name="Raw Speaker Name") for speaker in ("S1", "S2", "S3", "S4")],
        transcript=[dict(speaker=speaker, start=start, end=end)
                    for speaker, start, end in [("S1", 0, 4), ("S1", 2, 3), ("S2", 5, 6), ("S3", 10, 12)]],
        links=[dict(speaker="S1", person="Person A", status="linked", method=["caption"], confidence=0.9),
               dict(speaker="S2", person="Person B", status="linked"),
               dict(speaker="S3", person="Person C", status="linked"),
               dict(speaker="S4", person=None, status="unlinked")],
        timings={"total": 10},
    ))
    write_json(tmp_path / "runs/clip-b/brief.json", dict(
        people=[], cards=[dict(speaker="S1", name="Dr Lena Fischer")],
        speakers=[dict(speaker="S1")], timings={"total": 12},
    ))
    (tmp_path / "runs/clip-d").mkdir()
    (tmp_path / "runs/clip-a/faces").mkdir()
    for name, value in [(thumbnail, 0), ("faces/person-b.jpg", 255)]:
        assert cv2.imwrite(str(tmp_path / "runs/clip-a" / name), np.full((64, 64, 3), value, np.uint8))
    return tmp_path


def run_scorer(root, split="all"):
    prefix = root / "out" / "score.v1"
    eval_score.main([
        "--videos", str(root / "videos.json"), "--labels", str(root / "labels"),
        "--runs", str(root / "runs"), "--split", split, "--out", str(prefix), "--tag", "Synthetic",
    ])
    return (json.loads((prefix.parent / "score.v1.json").read_text(encoding="utf-8")),
            (prefix.parent / "score.v1.md").read_text(encoding="utf-8"))


def test_score_reports(evaluation, monkeypatch):
    face = np.array([4, 4, 56, 56, 20, 20, 44, 20, 32, 30, 23, 42, 41, 42, 0.99])

    class Detector:
        def setInputSize(self, size):
            assert size == (64, 64)

        def detect(self, frame):
            return 1, None if frame[0, 0, 0] else face[None, :]

    def model_path(key):
        assert key == "face_detection_yunet"
        return evaluation / "synthetic.onnx"

    def create(model, config, size, threshold):
        assert (model, config, size, threshold) == (str(evaluation / "synthetic.onnx"), "", (320, 320), 0.85)
        return Detector()

    monkeypatch.setattr(eval_score.visual, "_model_path", model_path)
    monkeypatch.setattr(cv2, "FaceDetectorYN", type("Factory", (), {"create": staticmethod(create)}))
    results, markdown = run_scorer(evaluation)
    first, second, missing_dir, missing_brief = results["videos"]
    assert first["predicted_names"] == ["MAYA LIM", "COL ARJUN RAO", "Spurious Output"]
    assert set(first["candidate_names"]) == {"OCR Noise", "IVO DUSK", "Evidence Glitch"}
    assert set(first["junk_name_list"]) == {"OCR Noise", "Evidence Glitch", "Spurious Output"}
    assert first["junk_names"] == 3
    assert first["name_precision"] == first["name_recall"] == pytest.approx(2 / 3)
    assert first["role_accuracy"] == first["role_coverage"] == 1
    assert first["speaker_count"] == 4
    assert first["speaker_count_error"] == 0
    assert first["link_precision"] == 0.5
    assert first["link_coverage"] == pytest.approx(1 / 3)
    assert first["unnamed_links"] == first["link_to_unnamed_face_for_named_person"] == 1
    assert [link["correct"] for link in first["links"]] == [True, False, None]
    assert first["links"][0]["overlap_fraction"] == 0.5
    assert first["links"][0]["method"] == ["caption"]
    assert first["links"][0]["confidence"] == 0.9
    assert first["frontal_rate"] == 0.5
    assert [row["frontal"] for row in first["frontal_details"]] == [True, False]
    assert first["rtf"] == 0.5
    assert second["name_matches"] == {"Dr Lena Fischer": "Léna Fischer"}
    assert second["role_accuracy"] == second["role_coverage"] == 0
    assert second["speaker_count_error"] == 2
    assert second["frontal_rate"] is None
    assert missing_dir["status"] == missing_brief["status"] == "missing"

    summary = results["aggregates"]["all"]
    assert summary["missing"] == summary["scored"] == 2
    assert summary["name_precision"] == 0.75
    assert summary["name_recall"] == 0.6
    assert summary["role_accuracy"] == pytest.approx(2 / 3)
    assert summary["speaker_count_error"] == 1
    assert summary["junk_names"] == 3
    assert summary["total_runtime_s"] == 22
    assert summary["median_runtime_s"] == 11
    assert summary["rtf"] == pytest.approx(0.44)
    assert "# Evaluation (Synthetic)" in markdown
    assert "| clip-c | heldout |" in markdown
    assert "| **Aggregate** | dev |" in markdown
    assert "| **Aggregate** | heldout |" in markdown


def test_unavailable_detector(evaluation, monkeypatch):
    def unavailable(_):
        raise RuntimeError("Synthetic missing model")

    monkeypatch.setattr(eval_score.visual, "_model_path", unavailable)
    results, _ = run_scorer(evaluation, "dev")
    assert list(results["aggregates"]) == ["dev"]
    assert [row["id"] for row in results["videos"]] == ["clip-a", "clip-d"]
    first = results["videos"][0]
    assert first["frontal_rate"] is None
    assert [row["frontal"] for row in first["frontal_details"]] == ["unknown", "unknown"]


def test_name_matching():
    aliases = [{"lena fischer", "lena finch"}, {"lena fisher"}, {"arjun rao"}]
    assert eval_score.best_match(eval_score.normalize_name("Dr. LÉNA Fisher"), aliases) == 1
    assert eval_score.best_match(eval_score.normalize_name("Lt. Col. Rao, Arjun"), aliases) == 2
    assert eval_score.best_match(eval_score.normalize_name("Lena Finch"), aliases) == 0
    assert eval_score.best_match(eval_score.normalize_name("Lena Ficher"), aliases[:1]) == 0
