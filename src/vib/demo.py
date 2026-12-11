"""Offline demo: run the real pipeline on a generated clip with scripted models.

The demo needs FFmpeg but no model downloads and no network. It builds a short
clip whose "voices" are two plain tones, then runs ``analyze`` with a scripted
speech model and a scripted voice model. Everything after the models (speaker
clustering, names from self-introductions, the summary and the reports) is
the same code a real run uses. The people and places are fictional.

The last two lines are in Mandarin and Malay so the demo shows the per-line
language check: the scripted model "hears" a line's language from its tone, and
returns the line and its English translation as Whisper would.
"""
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

SAMPLE_RATE = 16000

# (start, end, speaker tone in Hz, line). Fictional people and places only.
SCRIPT = [
    (0.0, 5.0, 300, "Good evening, I'm Ilsa Vardane, reporting from Veldrin Station in Valdrel."),
    (5.0, 10.0, 300, "The station closed on Monday after inspectors found cracks in the main platform."),
    (10.0, 14.0, 300, "Repairs are expected to take three weeks, and commuters are moving to buses."),
    (14.0, 19.0, 700, "My name is Oren Kestle and I lead the repair team at the Valdrel Transit Authority."),
    (19.0, 24.0, 700, "We found the cracks during a routine inspection, so closing the station was the safe choice."),
    (24.0, 30.0, 700, "Will the buses cope with the morning rush? We are adding forty extra buses from Tuesday."),
    (30.0, 36.0, 300, "The Valdrel Transit Authority says Veldrin Station will reopen on the twenty-first of March."),
    (36.0, 42.0, 350, "交通局表示，额外的巴士将从周二开始运行。"),
    (42.0, 48.0, 750, "Stesen Veldrin akan dibuka semula selepas pemeriksaan keselamatan terakhir."),
]
# Tone of a non-English line -> (Whisper language code, English translation).
OTHER_LANGUAGES = {
    350: ("zh", "The transit authority said the extra buses will start running on Tuesday."),
    750: ("ms", "Veldrin Station will reopen after a final safety inspection."),
}
DURATION = SCRIPT[-1][1]
TITLE = "Veldrin Station closure (fictional demo)"


class ScriptedWhisper:
    """Stands in for faster-whisper and returns the fictional script."""

    def __init__(self, model, *, device, compute_type):
        pass

    def detect_language(self, audio):
        language = _tone_language(audio)
        if language == "en":
            return "en", 0.97, [("en", 0.97)]
        return language, 0.93, [(language, 0.93), ("en", 0.05)]

    def transcribe(self, audio, *, task, language):
        info = SimpleNamespace(language="en", language_probability=1.0)
        if len(audio) < DURATION * SAMPLE_RATE * 0.9:
            # A single line sent back for its own language: return just that line.
            tone = _main_tone(audio)
            line = next(text for _, _, freq, text in SCRIPT if freq == tone)
            text = OTHER_LANGUAGES[tone][1] if task == "translate" else line
            return iter([SimpleNamespace(start=0.0, end=len(audio) / SAMPLE_RATE, text=text)]), info
        return (SimpleNamespace(start=start, end=end, text=text) for start, end, _, text in SCRIPT), info


def _main_tone(samples) -> float:
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    spectrum = np.abs(np.fft.rfft(samples))
    peak = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)[int(spectrum.argmax())]
    return min({freq for _, _, freq, _ in SCRIPT}, key=lambda freq: abs(freq - peak))


def _tone_language(samples) -> str:
    return OTHER_LANGUAGES.get(_main_tone(samples), ("en",))[0]


def tone_voice(samples):
    """Stands in for the voice model: the main tone of a window is its 'voice'."""
    return np.array([1.0, 0.0]) if _main_tone(samples) < 500 else np.array([0.0, 1.0])


def make_clip(path: Path) -> Path:
    """Write the demo clip: a plain background with one tone per fictional speaker."""
    tones = "+".join(
        f"between(t,{start},{end})*sin(2*PI*{freq}*t)" for start, end, freq, _ in SCRIPT
    )
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y",
             "-f", "lavfi", "-i", f"color=c=0x1d3557:size=320x180:rate=5:duration={DURATION}",
             "-f", "lavfi", "-i", f"aevalsrc='0.5*({tones})':s={SAMPLE_RATE}:d={DURATION}",
             "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
            check=True, capture_output=True,
        )
    except FileNotFoundError:
        raise RuntimeError("Install FFmpeg and make ffmpeg and ffprobe available on PATH.") from None
    except subprocess.CalledProcessError:
        raise RuntimeError("FFmpeg could not build the demo clip.") from None
    return path


def run_demo(out: Path):
    from .cli import analyze

    with TemporaryDirectory(prefix="vib-demo-") as temporary:
        clip = make_clip(Path(temporary) / "veldrin-demo.mp4")
        brief = analyze(
            str(clip), out, faces=False, scenes=True, title=TITLE,
            model_factory=ScriptedWhisper, speaker_embedder=tone_voice,
        )
    return brief
