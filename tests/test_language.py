import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from vib import cli
from vib.transcribe import transcribe


def test_forced_english(tmp_path, monkeypatch):
    model = Mock()
    model.transcribe.return_value = (
        [SimpleNamespace(start=0, end=1, text="Hello")], None,
    )
    audio = np.ones(16000, dtype=np.float32)
    original_analyze = cli.analyze

    def analyze(*args, **kwargs):
        return original_analyze(*args, **kwargs, model_factory=lambda *a, **k: model)

    mock_media(monkeypatch, audio)
    monkeypatch.setattr(cli, "analyze", analyze)
    assert cli.main(["analyze", "clip.mp4", "--out", str(tmp_path), "--language", "EN",
                     "--no-faces", "--no-speakers"]) == 0
    model.detect_language.assert_not_called()
    model.transcribe.assert_called_once_with(audio, task="transcribe", language="en")
    brief = json.loads((tmp_path / "brief.json").read_text())
    assert brief["language"] == "en"
    assert brief["language_probability"] is brief["language_detected"] is None
    assert brief["language_reason"] == "forced by --language"
    assert brief["transcript"][0]["english"] == "Hello"
    assert "Language reason: forced by --language" in (tmp_path / "brief.html").read_text()
    assert "Language reason: forced" in (tmp_path / "brief.md").read_text()


def mock_media(monkeypatch, audio):
    monkeypatch.setattr(cli, "fetch", lambda *a, **k: (
        a[1] / "clip.mp4", {"title": "Clip", "url": None, "uploader": None, "license": None},
    ))
    monkeypatch.setattr(cli, "extract_audio", lambda *a: (True, len(audio) / 16000))
    monkeypatch.setattr(cli, "_read_pcm_wav", lambda *a: audio)
    monkeypatch.setattr(cli, "analyze_visual", lambda *a, **k: ([], [], {}, []))


@pytest.mark.parametrize("detected_probability", [0.98, 0.90, 0.899])
def test_high_confidence_french_vote(detected_probability):
    audio = np.arange(180 * 16000, dtype=np.float32)
    model = Mock()
    model.detect_language.return_value = ("fr", detected_probability, [("en", 0.02)])
    model.transcribe.return_value = ([SimpleNamespace(start=0, end=1, text="Bonjour")], None)
    segments, language, probability = transcribe(None, model_factory=lambda *a, **k: model, audio=audio)
    assert language == "fr" and probability == pytest.approx(detected_probability)
    assert segments.language_metadata["language_reason"] == "auto-detect vote"
    windows = [call.args[0] for call in model.detect_language.call_args_list]
    assert 3 <= len(windows) <= 5
    assert all(0 < len(window) <= 30 * 16000 for window in windows)
    assert windows[0][0] == audio[0] and windows[-1][-1] == audio[-1]
    assert all(left[-1] < right[0] for left, right in zip(windows, windows[1:]))
    assert [(call.kwargs["task"], call.kwargs["language"]) for call in model.transcribe.call_args_list] == [
        ("transcribe", "fr"), ("translate", "fr"),
    ]


def test_second_place_english_does_not_override_language(tmp_path, monkeypatch):
    audio = np.ones(25 * 16000, dtype=np.float32)
    mock_media(monkeypatch, audio)
    model = Mock()
    model.detect_language.side_effect = [
        ("ms", 0.85, [("en", 0.13), ("fr", 0.02)]),
        ("ms", 0.87, [("en", 0.12), ("fr", 0.01)]),
        ("ms", 0.89, [("en", 0.11)]),
    ]
    model.transcribe.return_value = ([SimpleNamespace(start=0, end=1, text="Hello")], None)
    cli.analyze("clip.mp4", tmp_path, faces=False, no_speakers=True, model_factory=lambda *a, **k: model)
    assert [call.kwargs["language"] for call in model.transcribe.call_args_list] == ["ms", "ms"]
    brief = json.loads((tmp_path / "brief.json").read_text())
    assert brief["language"] == brief["language_detected"] == "ms"
    assert brief["language_probability"] == pytest.approx(0.87)
    assert brief["language_reason"] == "auto-detect vote"


def test_language_vote_can_favor_english_over_a_misclassified_window():
    audio = np.ones(25 * 16000, dtype=np.float32)
    model = Mock()
    model.detect_language.side_effect = [
        ("ms", 0.52, [("en", 0.48)]),
        ("en", 0.60, [("ms", 0.40)]),
        ("en", 0.63, [("ms", 0.37)]),
    ]
    model.transcribe.return_value = ([], None)
    _, language, probability = transcribe(None, model_factory=lambda *a, **k: model, audio=audio)
    assert language == "en"
    assert probability == pytest.approx((0.48 + 0.60 + 0.63) / 3)


@pytest.mark.parametrize("scores,chosen", [
    (None, "ms"),
    ([("ms", 0.81), ("en", 0.19)], "ms"),
])
def test_detection_fallback(scores, chosen):
    info = SimpleNamespace(language="ms", language_probability=0.81, all_language_probs=scores)
    infer = Mock(return_value=([], info))
    model = SimpleNamespace(transcribe=infer)
    audio = np.ones(16000, dtype=np.float32)
    _, language, _ = transcribe(None, model_factory=lambda *a, **k: model, audio=audio)
    assert language == chosen
    assert [call.kwargs for call in infer.call_args_list] == [
        {"task": "transcribe"}, {"task": "transcribe", "language": chosen},
    ]


@pytest.mark.parametrize("code", ["", "english", "e1", "en-US"])
def test_invalid_language_code(code, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["analyze", "clip.mp4", "--out", str(tmp_path), "--language", code])
    assert error.value.code == 2
    assert "use a Whisper language code" in capsys.readouterr().err


def test_language_vote_weights_detected_speech_duration():
    from vib.transcribe import _language_vote

    audio = np.repeat([1, 2, 3], 160000)
    model = Mock()
    model.detect_language.side_effect = [
        ("ms", 0.9, [("en", 0.1)]),
        ("en", 0.8, [("ms", 0.2)]),
    ]

    def speech(window, **options):
        assert options["speech_pad_ms"] == 0
        length = {1: 16000, 2: 128000, 3: 0}[window[0]]
        return [{"start": 0, "end": length}] if length else []

    language, probability, _ = _language_vote(model, audio, speech)
    assert language == "en"
    assert probability == pytest.approx((0.1 + 8 * 0.8) / 9)
