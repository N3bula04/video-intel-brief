"""Per-line language check for mixed-language video."""
import json
from types import SimpleNamespace

import numpy as np

from vib import cli
from vib.report import language_mix_text
from vib.transcribe import check_line_languages, language_mix, transcribe

RATE = 16000


class MixedWhisper:
    """English video where 4-8 s is Mandarin. Audio level marks the language."""

    def __init__(self, languages):
        # languages: level -> (code, probability)
        self.languages = languages
        self.calls = []

    def detect_language(self, audio):
        # The level most of the clip is at decides the language.
        code, probability = self.languages[round(float(np.median(audio)), 1)]
        return code, probability, [(code, probability), ("en", 1 - probability)]

    def transcribe(self, audio, *, task, language):
        self.calls.append((task, language, len(audio)))
        if len(audio) == 12 * RATE:
            rows = [(0, 4, "Good evening from Valdrel."), (4, 8, "Garbled English guess."),
                    (8, 12, "Back to the studio.")]
        elif task == "translate":
            rows = [(0, 4, "The buses start on Tuesday.")]
        else:
            rows = [(0, 4, "巴士周二开始运行。")]
        return (SimpleNamespace(start=a, end=b, text=t) for a, b, t in rows), None


def mixed_audio():
    audio = np.full(12 * RATE, 0.2, dtype=np.float32)
    audio[4 * RATE:8 * RATE] = 0.5
    return audio


def test_mandarin_line_in_english_video_is_redone_and_translated():
    model = MixedWhisper({0.2: ("en", 0.97), 0.5: ("zh", 0.91)})
    transcript, language, _ = transcribe(None, model_factory=lambda *a, **k: model, audio=mixed_audio())
    assert language == "en"
    mandarin = transcript[1]
    assert mandarin["language"] == "zh" and mandarin["text"] == "巴士周二开始运行。"
    assert mandarin["english"] == "The buses start on Tuesday."
    assert mandarin["english_source"] == "machine translation"
    assert transcript[0]["language"] == "en" and transcript[0]["english_source"] == "original"
    assert ("translate", "zh", 4 * RATE) in model.calls
    meta = transcript.language_metadata
    assert meta["lines_in_other_language"] == 1 and meta["line_language_check"] == "on"
    assert [row["language"] for row in meta["language_mix"]] == ["en", "zh"]


def test_unsure_guess_keeps_the_main_language():
    model = MixedWhisper({0.2: ("en", 0.97), 0.5: ("zh", 0.55)})
    transcript, _, _ = transcribe(None, model_factory=lambda *a, **k: model, audio=mixed_audio())
    assert [row["language"] for row in transcript] == ["en", "en", "en"]
    assert transcript[1]["text"] == "Garbled English guess."


def test_malay_and_indonesian_are_not_switched():
    model = MixedWhisper({0.2: ("ms", 0.9), 0.5: ("id", 0.95)})
    transcript = [{"start": 0, "end": 4, "text": "a", "english": "a"},
                  {"start": 4, "end": 8, "text": "b", "english": "b"}]
    assert check_line_languages(model, mixed_audio(), transcript, "ms") == 0
    assert [row["language"] for row in transcript] == ["ms", "ms"]
    assert model.calls == []


def test_short_lines_are_not_checked():
    model = MixedWhisper({})
    transcript = [{"start": 4.0, "end": 5.5, "text": "Hai", "english": None}]
    assert check_line_languages(model, mixed_audio(), transcript, "en") == 0
    assert transcript[0]["language"] == "en" and transcript[0]["language_probability"] is None


def test_no_translate_leaves_english_empty_for_other_languages():
    model = MixedWhisper({0.2: ("en", 0.97), 0.5: ("ms", 0.9)})
    transcript, _, _ = transcribe(None, translate=False, model_factory=lambda *a, **k: model,
                                  audio=mixed_audio())
    assert transcript[1]["language"] == "ms" and transcript[1]["english"] is None
    assert transcript[1]["english_source"] is None
    assert all(task == "transcribe" for task, _, _ in model.calls)


def test_single_language_flag_skips_the_check(tmp_path, monkeypatch):
    model = MixedWhisper({0.2: ("en", 0.97), 0.5: ("zh", 0.91)})
    audio = mixed_audio()
    monkeypatch.setattr(cli, "fetch", lambda *a, **k: (
        a[1] / "clip.mp4", {"title": "Clip", "url": None, "uploader": None, "license": None},
    ))
    monkeypatch.setattr(cli, "extract_audio", lambda *a: (True, len(audio) / RATE))
    monkeypatch.setattr(cli, "_read_pcm_wav", lambda *a: audio)
    monkeypatch.setattr(cli, "analyze_visual", lambda *a, **k: ([], [], {}, []))
    original = cli.analyze
    monkeypatch.setattr(cli, "analyze", lambda *a, **k: original(*a, **k, model_factory=lambda *x, **y: model))
    assert cli.main(["analyze", "clip.mp4", "--out", str(tmp_path), "--no-faces", "--no-speakers",
                     "--no-names", "--single-language"]) == 0
    brief = json.loads((tmp_path / "brief.json").read_text())
    assert brief["line_language_check"] == "off"
    assert [row["language"] for row in brief["transcript"]] == ["en", "en", "en"]


def test_language_mix_and_report_lines():
    transcript = [
        {"start": 0, "end": 30, "text": "Hello", "english": "Hello", "language": "en",
         "english_source": "original", "speaker": "Speaker 1"},
        {"start": 30, "end": 40, "text": "Selamat pagi", "english": "Good morning", "language": "ms",
         "english_source": "machine translation", "speaker": "Speaker 2"},
    ]
    mix = language_mix(transcript)
    assert [(row["name"], row["share"]) for row in mix] == [("English", 0.75), ("Malay", 0.25)]
    brief = {"language_mix": mix, "transcript": transcript}
    assert language_mix_text(brief).startswith("Languages heard: English 75%, Malay 25%")
    assert language_mix_text({"language_mix": mix[:1]}) is None


def test_demo_translates_its_mandarin_and_malay_lines(tmp_path):
    assert cli.main(["demo", "--out", str(tmp_path)]) == 0
    brief = json.loads((tmp_path / "brief.json").read_text(encoding="utf-8"))
    other = [row for row in brief["transcript"] if row["language"] != "en"]
    assert [(row["language"], row["speaker"]) for row in other] == [("zh", "Speaker 1"), ("ms", "Speaker 2")]
    assert all(row["english_source"] == "machine translation" and row["english"] for row in other)
    markdown = (tmp_path / "brief.md").read_text(encoding="utf-8")
    assert "machine translation" in markdown and "| Malay |" in markdown
    assert "Languages heard: English 75%" in markdown
