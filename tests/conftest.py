import subprocess
import wave
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(scope="session")
def synthetic_media(tmp_path_factory):
    root = tmp_path_factory.mktemp("media")
    clip, silent = root / "clip.mp4", root / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         "testsrc=size=96x64:rate=10:duration=3", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=3", "-c:v", "mpeg4", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-shortest", str(clip)],
        check=True, capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(clip), "-an", "-c:v", "copy", str(silent)],
        check=True, capture_output=True,
    )
    return clip, silent


@pytest.fixture
def synthetic_wav(tmp_path):
    wav = tmp_path / "audio.wav"
    with wave.open(str(wav), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes(np.array([-32768, -16384, 0, 16384, 32767], dtype=np.int16).tobytes())
    return wav


@pytest.fixture
def fake_whisper():
    class FakeWhisper:
        def __init__(self, model, *, device, compute_type):
            assert (model, device, compute_type) == ("small", "cpu", "int8")

        def detect_language(self, audio):
            return "fr", 0.98, [("fr", 0.98), ("en", 0.02)]

        def transcribe(self, audio, *, task, language):
            assert isinstance(audio, np.ndarray)
            assert audio.dtype == np.float32
            assert audio.ndim == 1
            info = SimpleNamespace(language="fr", language_probability=0.98)
            if task == "translate":
                assert language == "fr"
                rows = [(0, 0.6, "Valdrel opened the meeting."), (0.6, 1, "The topic was transit."),
                        (1, 2.8, "Veldrin Station needs repairs.")]
            else:
                rows = [(0, 1, "Réunion à Valdrel."), (1, 2.8, "Réparer la gare.")]
            return (SimpleNamespace(start=a, end=b, text=t) for a, b, t in rows), info

    return FakeWhisper


@pytest.fixture
def fake_faces():
    class Detector:
        def setInputSize(self, size):
            assert size[0] >= 32 and size[1] >= 32

        def detect(self, frame):
            detections = np.zeros((3, 15), dtype=np.float32)
            detections[:, :4] = [[2, 2, 12, 12], [16, 2, 12, 12], [30, 2, 12, 12]]
            detections[:, -1] = [0.99, 0.93, 0.25]
            return 1, detections

    class Embedder:
        def alignCrop(self, frame, face):
            return int(face[0])

        def feature(self, x):
            return np.array([1, 0] if x == 2 else [0, 1], dtype=np.float32)

    return Detector(), Embedder()


@pytest.fixture
def synthetic_crop():
    return np.full((16, 12, 3), 100, dtype=np.uint8)
