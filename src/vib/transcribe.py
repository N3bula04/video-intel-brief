"""Transcribe audio and retain source timestamps during translation."""
import wave
from pathlib import Path

import numpy as np


class Transcript(list):
    """Transcript segments with language metadata, preserving three-value unpacking."""

    def __init__(self, segments=(), **language_metadata):
        super().__init__(segments)
        self.language_metadata = language_metadata


def _read_pcm_wav(wav: Path) -> np.ndarray:
    """Read the 16 kHz mono PCM WAV produced by extract_audio."""
    with wave.open(str(wav), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected a 16 kHz mono 16-bit PCM WAV.")
        samples = source.readframes(source.getnframes())
    return np.frombuffer(samples, dtype=np.int16).astype(np.float32) / 32768.0


def align_translation(original: list[dict], translated: list[dict]) -> None:
    """Assign each translated span once, to the source span it overlaps most."""
    if len(original) == len(translated):
        for source, english in zip(original, translated):
            source["english"] = english["text"]
        return
    for english in translated:
        overlaps = [
            min(source["end"], english["end"]) - max(source["start"], english["start"])
            for source in original
        ]
        if overlaps and max(overlaps) > 0:
            source = original[overlaps.index(max(overlaps))]
            source["english"] = " ".join(filter(None, [source["english"], english["text"]]))


def _language_vote(model, audio, speech_timestamps=None):
    samples_per_ten_seconds = 10 * 16000
    count = min(5, 1 + (len(audio) - 1) // samples_per_ten_seconds)
    length = min(30 * 16000, len(audio) // count)
    totals = {}
    speech_samples = 0
    for start in np.linspace(0, len(audio) - length, count, dtype=int):
        window = audio[start:start + length]
        if not np.any(window):
            continue
        if speech_timestamps is not None:
            chunks = speech_timestamps(window, speech_pad_ms=0)
            if not chunks:
                continue
            window = np.concatenate([window[chunk["start"]:chunk["end"]] for chunk in chunks])
        weight = len(window)
        code, probability, scores = model.detect_language(window)
        speech_samples += weight
        scores = dict(scores or ())
        scores[code] = probability
        for code, probability in scores.items():
            totals[code] = totals.get(code, 0.0) + weight * float(probability)
    if not totals:
        # A missed speech region should still get the normal model vote.
        if speech_timestamps is not None:
            return _language_vote(model, audio)
        return None, None, {}
    scores = {code: total / speech_samples for code, total in totals.items()}
    detected = max(scores, key=scores.get)
    return detected, scores[detected], scores


def transcribe(wav: Path, model_name="small", translate=True, model_factory=None, *, audio=None, language=None):
    if audio is None:
        audio = _read_pcm_wav(wav)
    if not len(audio):
        return Transcript(language_reason="no speech"), None, None
    speech_timestamps = None
    if model_factory is None:
        from faster_whisper import WhisperModel
        from faster_whisper.vad import get_speech_timestamps

        model_factory = WhisperModel
        speech_timestamps = get_speech_timestamps
    try:
        model = model_factory(model_name, device="cpu", compute_type="int8")
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the Whisper speech model '{model_name}': {exc}. "
            "Named models download from Hugging Face on first use, so check your connection, "
            "or pass --model with the path to a local faster-whisper model folder."
        ) from exc

    def segments(task):
        spans, _ = model.transcribe(audio, task=task, language=language)
        return [
            {"start": float(span.start), "end": float(span.end), "text": span.text.strip(),
             "english": None}
            for span in spans
        ]

    detected = detected_probability = probability = None
    if language is not None:
        language = language.lower()
        reason = "forced by --language"
    else:
        if getattr(getattr(model, "model", None), "is_multilingual", True) is False:
            detected, detected_probability, scores = "en", 1.0, {}
            reason = "English-only model"
        elif callable(getattr(model, "detect_language", None)):
            detected, detected_probability, scores = _language_vote(model, audio, speech_timestamps)
            reason = "auto-detect vote"
        else:
            _, info = model.transcribe(audio, task="transcribe")
            detected, detected_probability = info.language, float(info.language_probability)
            scores = dict(getattr(info, "all_language_probs", None) or ())
            scores[detected] = detected_probability
            reason = "auto-detect from transcription"
        language = detected
        if language is None:
            return Transcript(language_reason="no speech"), None, None
        probability = float(scores.get(language, detected_probability))

    original = Transcript(segments("transcribe"), language_detected=detected,
                          language_detected_probability=detected_probability, language_reason=reason)
    if language == "en":
        for source in original:
            source["english"] = source["text"]
    elif translate and original:
        align_translation(original, segments("translate"))
    return original, language, probability
