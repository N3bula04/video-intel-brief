"""Regression tests for caption reading without faces, Markdown quotes,
model-download errors, topic capitals and the documented Codex timeout."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vib import names
from vib.report import _markdown_text
from vib.summarize import topic_line
from vib.transcribe import transcribe

ROOT = Path(__file__).resolve().parents[1]


def _caption_engine():
    def engine(crop):
        return SimpleNamespace(
            boxes=(((0, 0), (100, 0), (100, 20), (0, 20)),),
            txts=("Neris Velan",),
            scores=(np.float32(0.9),),
        )
    return engine


def test_captions_are_read_on_a_schedule_without_faces(monkeypatch):
    seen = {}

    def frames(media, *, selected, nearest=False):
        seen.update(selected=selected, nearest=nearest)
        return [(stamp, np.full((120, 1280, 3), stamp * 20, dtype=np.uint8)) for stamp in sorted(selected)]

    monkeypatch.setattr(names, "_ocr_engine", lambda **kwargs: _caption_engine())
    monkeypatch.setattr(names, "_recovery_stamps", lambda *args: set())
    monkeypatch.setattr(names, "keyframes", frames)
    hits, status = names.read_captions(None, {}, observations=(), duration=9)

    assert seen == {"selected": {0, 2.5, 5, 7.5}, "nearest": True}
    assert status.startswith("OCR complete")
    assert {hit["timestamp"] for hit in hits} == {0, 2.5, 5, 7.5}
    assert {hit["text"] for hit in hits} == {"Neris Velan"}


def test_captions_without_faces_or_duration_are_still_skipped(monkeypatch):
    monkeypatch.setattr(names, "keyframes", lambda *args, **kwargs: pytest.fail("decoded media"))
    assert names.read_captions(None, {}) == ([], "OCR skipped (no sampled visual observations)")
    assert names.read_captions(None, {}, duration=0) == ([], "OCR skipped (no sampled visual observations)")


def test_markdown_keeps_apostrophes_and_quotes_readable():
    assert _markdown_text("I'm Maya Lim") == "I'm Maya Lim"
    assert _markdown_text('She said "yes"') == 'She said "yes"'
    assert "&#x27;" not in _markdown_text("it's") and "&#" not in _markdown_text("it's")
    # Angle brackets and ampersands stay escaped so the Markdown cannot carry HTML.
    assert _markdown_text("<b>Neris</b> & co") == "&lt;b&gt;Neris&lt;/b&gt; &amp; co"


def test_failed_model_download_names_the_model_and_the_way_out():
    def blocked(name, *, device, compute_type):
        raise OSError("403 Forbidden")

    with pytest.raises(RuntimeError) as error:
        transcribe(Path("unused.wav"), "small", model_factory=blocked, audio=np.ones(16000, np.float32))
    message = str(error.value)
    assert "Whisper speech model 'small'" in message
    assert "403 Forbidden" in message and "Hugging Face" in message and "--model" in message


def test_topic_line_keeps_name_capitals(monkeypatch):
    def unavailable():
        raise OSError

    monkeypatch.setattr("vib.entities._load_nlp", unavailable)
    assert topic_line([
        {"text": "Good evening, this is Harbour News."},
        {"text": "Maya Lim reports for Harbour News tonight."},
        {"text": "Thanks to Maya Lim."},
    ]) == "Harbour News · Maya Lim"
    # A phrase that only gains a capital at the start of a sentence stays lowercase.
    assert topic_line([
        {"text": "Ferry queues grew again."},
        {"text": "Officials blamed ferry queues on repairs."},
    ]) == "ferry queues"


def test_readme_codex_timeout_matches_the_code():
    code = (ROOT / "src" / "vib" / "codex_summary.py").read_text()
    default = re.search(r'VIB_CODEX_TIMEOUT", "(\d+)"', code).group(1)
    readme = (ROOT / "README.md").read_text()
    stated = re.findall(r"(\d+)-second", readme)
    assert stated and set(stated) == {default}
