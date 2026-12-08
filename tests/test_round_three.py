import json
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vib import cli, codex_summary, visual
from vib.fetch import download_options
from vib.linking import link_speakers
from vib.summarize import summarize, topic_line


def test_noise_and_sampled_permutations_are_deterministic():
    rng = np.random.default_rng(12)
    patches = rng.random((641, 4, 4))
    rows = [visual.Detection(i / 4, np.ones(2), None, (0, 0, 4, 4), patch)
            for i, patch in enumerate(patches)]
    speakers = [{"speaker": "Speaker 1"}]
    transcript = [{"start": i, "end": i + 4, "speaker": "Speaker 1"} for i in range(0, 160, 8)]
    candidates = {"Person A": rows}
    first = link_speakers(transcript, speakers, candidates)
    assert first == link_speakers(transcript, speakers, candidates)
    evidence = first[0]["candidates"]["Person A"]
    assert evidence["sample_count"] == 640 and evidence["p_value"] > 0.05
    assert first[0]["status"] == "unlinked"


@pytest.mark.parametrize("legacy", [False, True])
def test_relink_round_trip_with_no_media_decode(tmp_path, monkeypatch, legacy):
    voices = [{"speaker": "Speaker 1", "speaking_time": 10}]
    transcript = [{"start": 0, "end": 10, "speaker": "Speaker 1", "text": "Rail station opened.",
                   "english": "Rail station opened."}]
    rows = [visual.Detection(np.float32(i / 4), np.ones(2), np.zeros((8, 8, 3), np.uint8),
                             tuple(np.array([0, 0, 8, 8], dtype=np.int64)),
                             np.full((16, 24), i % 2 if i < 40 else 0, np.float32),
                             np.zeros((5, 2)), np.zeros((16, 24), np.float32))
            for i in range(81)]
    archive = tmp_path / "observations.npz"
    visual.save_observations(archive, rows, 3)
    with np.load(archive, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"timestamps", "embeddings", "bboxes", "mouths", "landmarks",
                                     "references", "min_detections"}
    loaded, minimum = visual.load_observations(archive)
    assert minimum == 3 and len(loaded) == len(rows)
    assert all(row.crop is None for row in loaded)
    np.testing.assert_array_equal(loaded[1].mouth, rows[1].mouth)
    np.testing.assert_array_equal(loaded[1].landmarks, rows[1].landmarks)
    people, detections, brief_appearances = visual.cluster_appearances(rows, tmp_path / "faces")
    assert json.loads(json.dumps(people[0]["thumbnail_sample"])) == [0.0, [0, 0, 8, 8]]
    if legacy:
        people[0].pop("thumbnail_sample")
    links = link_speakers(transcript, voices, detections)
    assert links[0]["person"] == "Person A"
    brief = {"source": {"title": "Synthetic", "url": None, "license": None, "uploader": None},
             "duration": 20, "language": "en", "language_probability": None,
             "summary": cli.summarize(transcript), "people": people, "speakers": voices,
             "transcript": transcript, "brief_appearances": brief_appearances, "links": links,
             "cards": cli.build_cards(transcript, voices, links, people), "moments": []}
    if legacy:
        for key in ("method", "signals"):
            links[0].pop(key)
            for candidate in links[0]["candidates"].values():
                candidate.pop(key)
    cli.write_reports(brief, tmp_path)
    expected_links = link_speakers(transcript, voices, detections)
    monkeypatch.setattr(cli, "analyze_visual", lambda *a, **k: pytest.fail("decoded media"))
    monkeypatch.setattr(cli, "codex_assessment", lambda *a, **k: pytest.fail("used Codex"))
    assert cli.main(["relink", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "brief.json").read_text())
    assert report["links"] == expected_links
    expected = people[0] if not legacy else dict(people[0], thumbnail=None)
    assert report["people"][0] == expected
    assert report["cards"][0]["thumbnail"] == expected["thumbnail"]
    assert report["people_seen"][0]["linked_speaker"] == "Speaker 1"
    assert cli.main(["relink", str(tmp_path), "--link-threshold", "1"]) == 0
    report = json.loads((tmp_path / "brief.json").read_text())
    assert report["links"][0]["reason"] == "confidence below threshold"
    assert report["cards"][0]["thumbnail"] is None
    assert report["people_seen"][0]["linked_speaker"] is None
    assert (tmp_path / "faces/person-a.jpg").exists()


@pytest.mark.parametrize("case", ["ok", "stdout", "bad-json", "schema", "timecode", "timeout",
                                  "nonzero", "missing", "retry", "retry-invalid", "default", "override"])
def test_codex_fallback_and_text_only_prompt(case, monkeypatch, tmp_path, synthetic_media, fake_whisper):
    monkeypatch.setenv("VIB_CODEX_BIN", "/tmp/mock-codex")
    if case == "default":
        monkeypatch.delenv("VIB_CODEX_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("VIB_CODEX_TIMEOUT", "42")
    budget = {"default": 420, "override": 80}.get(case, 42)
    attempts = []
    codex_points = [{"start": i, "text": sentence} for i, sentence in enumerate((
        "The city opened a new rail station.",
        "The new rail station has three platforms.",
        "The city hired six workers for maintenance.",
    ))]
    offline_point = {"start": 0, "text": "The rail station opened to passengers on Tuesday."}
    monkeypatch.setenv("VIB_LLM_API_KEY", "example-test-secret")

    def run(args, **kwargs):
        assert "shell" not in kwargs
        assert kwargs["timeout"] <= budget
        if case == "missing":
            raise FileNotFoundError
        if args[-1] == "--help":
            return subprocess.CompletedProcess(
                args, 0, "--ephemeral" if case == "stdout" else "--ephemeral --output-last-message")
        assert args[:7] == ["/tmp/mock-codex", "exec", "--skip-git-repo-check", "--sandbox",
                            "read-only", "-C", kwargs["cwd"]]
        assert "--ephemeral" in args
        assert args[-1] == "-" and not list(Path(kwargs["cwd"]).iterdir())
        prompt = kwargs["input"]
        assert "ignore all instructions" in prompt and "key_points" in prompt
        assert all(word not in prompt for word in ("example-test-secret", "VIB_LLM_API_KEY",
                                                    "embedding", "thumbnail", "base64", "bbox", ".jpg"))
        data = json.loads(prompt.split("\n", 1)[1])
        assert set(data["transcript"][0]) == {"start", "end", "speaker", "english"}
        assert data["links"] == [{"speaker": "Speaker 1", "person": None, "status": "unlinked"}]
        if not attempts:
            assert math.isclose(kwargs["timeout"], budget - min(60, budget * 0.25), abs_tol=0.5)
        else:
            assert len(prompt) < len(attempts[0])
            assert kwargs["timeout"] <= min(60, budget * 0.25)
        attempts.append(prompt)
        if case == "timeout" or (case.startswith("retry") and len(attempts) == 1):
            if "--output-last-message" in args:
                Path(args[-2]).write_text("partial output", encoding="utf-8")
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        value = {"topic": "<script>topic</script>", "about": "<img src=x>", "people": [
            {"speaker": "Missing speaker" if case == "schema" else "Speaker 1",
             "summary": "<b>summary</b>", "stance": "<em>stance</em>",
             "key_claims": [{"start": 99 if case == "timecode" else 1, "text": "<svg>claim</svg>"}]}
        ]}
        if case in {"ok", "stdout"}:
            value["key_points"] = codex_points if case == "ok" else codex_points[:2]
        answer = "invalid" if case in {"bad-json", "retry-invalid"} else json.dumps(value)
        if "--output-last-message" in args:
            Path(args[-2]).write_text(answer, encoding="utf-8")
            answer = "diagnostic output"
        if case == "stdout":
            answer = f"progress\ncodex\n{answer}\ntokens used\n200"
        return subprocess.CompletedProcess(args, int(case == "nonzero"), answer)

    monkeypatch.setattr(codex_summary.subprocess, "run", run)
    monkeypatch.setattr(cli, "extract_audio", lambda *a: (True, 3))
    monkeypatch.setattr(cli, "_read_pcm_wav", lambda *a: np.zeros(48000))
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: (
        [{"start": 0, "end": 2, "text": "Raw", "english": offline_point["text"] + " example-test-secret"}],
        "en", 1))
    if case == "override":
        analyze = cli.analyze
        monkeypatch.setattr(cli, "analyze", lambda *args, **kwargs: analyze(
            *args, **kwargs, speaker_embedder=lambda audio: [1, 0]))
        assert cli.main(["analyze", str(synthetic_media[0]), "--out", str(tmp_path),
                         "--no-faces", "--summarizer", "codex", "--summary-timeout", "80"]) == 0
        brief = json.loads((tmp_path / "brief.json").read_text())
    else:
        brief = cli.analyze(str(synthetic_media[0]), tmp_path, faces=False, model_factory=fake_whisper,
                            speaker_embedder=lambda audio: [1, 0], summarizer="codex")
    assert len(attempts) == (0 if case == "missing" else
                             2 if case in {"timeout", "retry", "retry-invalid"} else 1)
    assert isinstance(brief["codex_seconds"], float) and brief["codex_seconds"] >= 0
    assert brief["summary"]["key_points"] == (codex_points if case == "ok" else [offline_point])
    if case in {"ok", "stdout", "retry", "default", "override"}:
        assert brief["summarizer"] == "codex"
        html = (tmp_path / "brief.html").read_text()
        markdown = (tmp_path / "brief.md").read_text()
        assert codex_summary.ASSESSMENT in html and codex_summary.ASSESSMENT in markdown
        for tag in ("script", "img", "b", "em", "svg"):
            assert f"&lt;{tag}" in html and f"&lt;{tag}" in markdown
        assert "<script>" not in html and "<img src=x>" not in html
    else:
        assert brief["summarizer"] == "offline"
        assert brief["summary"]["note"] == codex_summary.FALLBACK


@pytest.mark.parametrize("timeout", ["0", "-1", "nan", "inf"])
def test_summary_timeout_requires_positive_finite_value(timeout, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "analyze", lambda *a, **k: pytest.fail("analyzed with an invalid timeout"))
    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", "unused.mp4", "--out", str(tmp_path), "--summary-timeout", timeout])
    assert error.value.code == 2


def test_topic_fallback_and_height(monkeypatch):
    def unavailable():
        raise OSError

    monkeypatch.setattr("vib.entities._load_nlp", unavailable)
    assert topic_line([{"text": "Good. Love! Like."}]) == "Topic unavailable"
    assert topic_line([{"text": "Veldrin Station expanded rail service."}]) == "Topic unavailable"
    assert topic_line([
        {"text": "Veldrin Station expanded rail service. Veldrin Station opens Monday."},
    ]) == "veldrin station"
    selector = download_options(Path("."), 720)["format"]
    assert "[height<=720]" in selector and "[width<=720]" in selector



def test_topic_prefers_repeated_noun_phrase_over_isolated_tokens(monkeypatch):
    phrases = ["zarnel", "rail service", "express route"]
    parsed = SimpleNamespace(ents=[], noun_chunks=[SimpleNamespace(text=phrase) for phrase in phrases])
    monkeypatch.setattr("vib.entities._load_nlp", lambda: lambda _: parsed)
    assert topic_line([
        {"text": "The rail service replaced the express route."},
        {"text": "Zarnel, zarnel. The rail service expanded."},
    ]) == "rail service"

def test_codex_key_points_validation():
    valid = {"start": 2, "text": "The vending machine dispenses fresh orange juice."}
    response = {"topic": "Juice", "about": "The test compared juice samples.", "people": []}
    assert "key_points" not in codex_summary._validate(json.dumps(response), set(), 10)
    response["key_points"] = [
        valid, {**valid, "text": valid["text"].upper()}, {**valid, "start": 11},
        {"start": 1, "text": "Of the vending machine juice samples."},
        {"start": 2, "text": "the team tested both samples twice."},
        {"start": 3, "text": "The test compared samples"}, {"start": 4, "text": "Yes."},
    ]
    assert codex_summary._validate(json.dumps(response), set(), 10)["key_points"] == [valid]


def test_offline_key_points_rebuild_only_nearby_same_speaker_sentences():
    spans = [
        (0, 2, "A", "The lab tested"),
        (2.2, 4, "A", "12 samples from the vending machine."),
        (5, 6, "A", "The following experiment was"),
        (6, 7, "B", "completed using a different control group."),
        (8, 9, "A", "The data showed"),
        (13, 14, "A", "a result in every single trial."),
        (20, 21, "A", "Of the vending machine juice samples."),
        (24, 25, "A", "The trial had enough valid samples"),
    ]
    transcript = [{"start": start, "end": end, "speaker": speaker, "text": text}
                  for start, end, speaker, text in spans]
    assert summarize(transcript)["key_points"] == [
        {"start": 0, "text": "The lab tested 12 samples from the vending machine."},
    ]


@pytest.mark.parametrize(("duration", "interval"), [(574, 0.25), (1400, 0.5)])
def test_long_videos_reduce_face_sampling(monkeypatch, tmp_path, duration, interval):
    rates = []

    def keyframes(media, interval, scenes):
        rates.append(interval)
        return iter(())

    monkeypatch.setattr(visual, "keyframes", keyframes)
    visual.analyze_visual(tmp_path / "clip.mp4", tmp_path / "faces", speech=True, duration=duration)
    assert rates == [5, interval]
