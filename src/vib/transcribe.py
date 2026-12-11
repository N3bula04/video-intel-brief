"""Transcribe audio and retain source timestamps during translation."""
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
# Whisper's language guess is unreliable on very short audio, so shorter lines keep
# the video's main language.
LINE_CHECK_SECONDS = 2.0
# How sure Whisper must be before a line is treated as another language.
LINE_SWITCH_PROBABILITY = 0.7
# Whisper often confuses these with each other; switching between them adds noise, not meaning.
CLOSE_LANGUAGES = [{"ms", "id"}]
LANGUAGE_NAMES = {
    "en": "English", "zh": "Chinese (Mandarin)", "yue": "Cantonese", "ms": "Malay",
    "id": "Indonesian", "ta": "Tamil", "hi": "Hindi", "th": "Thai", "vi": "Vietnamese",
    "tl": "Tagalog", "ja": "Japanese", "ko": "Korean", "fr": "French", "de": "German",
    "es": "Spanish", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic",
}
MACHINE_TRANSLATION = "machine translation"


def language_name(code) -> str:
    """Readable name for a Whisper language code, falling back to the code itself."""
    return LANGUAGE_NAMES.get(code, code or "unknown")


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


def _close(left, right) -> bool:
    return left == right or any({left, right} <= group for group in CLOSE_LANGUAGES)


def _text(model, clip, task, language) -> str:
    spans, _ = model.transcribe(clip, task=task, language=language)
    return " ".join(span.text.strip() for span in spans if span.text.strip())


def check_line_languages(model, audio, transcript, main_language, translate=True) -> int:
    """Mark each line's language and redo lines spoken in a different language.

    Mixed-language video (for example English with Mandarin or Malay) is common in
    Southeast Asia, but the main pass transcribes everything in one language. Each
    line of LINE_CHECK_SECONDS or more gets its own language guess. When Whisper is
    at least LINE_SWITCH_PROBABILITY sure that a line is in another language, the
    line is transcribed again in that language and, unless it is English, translated
    to English. Returns how many lines changed language.
    """
    switched = 0
    for line in transcript:
        line["language"] = main_language
        line["language_probability"] = None
        if line["end"] - line["start"] < LINE_CHECK_SECONDS:
            continue
        clip = audio[int(line["start"] * SAMPLE_RATE):int(line["end"] * SAMPLE_RATE)]
        if not np.any(clip):
            continue
        code, probability, scores = model.detect_language(clip)
        scores = dict(scores or ())
        scores[code] = probability
        if _close(code, main_language) or float(probability) < LINE_SWITCH_PROBABILITY:
            line["language_probability"] = float(scores.get(main_language, probability))
            continue
        text = _text(model, clip, "transcribe", code)
        if not text:
            continue
        line.update(text=text, language=code, language_probability=float(probability))
        if code == "en":
            line["english"] = text
        elif translate:
            line["english"] = _text(model, clip, "translate", code) or None
        else:
            line["english"] = None
        switched += 1
    for line in transcript:
        if line["language"] == "en":
            line["english_source"] = "original"
        else:
            line["english_source"] = MACHINE_TRANSLATION if line.get("english") else None
    return switched


def language_mix(transcript) -> list[dict]:
    """Share of transcribed speech time in each language, largest first."""
    seconds = {}
    for line in transcript:
        if line.get("language"):
            seconds[line["language"]] = seconds.get(line["language"], 0.0) + line["end"] - line["start"]
    total = sum(seconds.values())
    return [
        {"language": code, "name": language_name(code), "seconds": round(value, 1),
         "share": round(value / total, 3) if total else 0.0}
        for code, value in sorted(seconds.items(), key=lambda item: -item[1])
    ]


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


def transcribe(wav: Path, model_name="small", translate=True, model_factory=None, *, audio=None, language=None,
               line_languages=True):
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
    # A language the person forced is respected for every line.
    check = (line_languages and reason != "forced by --language"
             and callable(getattr(model, "detect_language", None)))
    if check:
        switched = check_line_languages(model, audio, original, language, translate)
    else:
        for line in original:
            line.update(language=language, language_probability=None,
                        english_source="original" if language == "en"
                        else (MACHINE_TRANSLATION if line.get("english") else None))
    original.language_metadata.update(
        language_mix=language_mix(original),
        line_language_check="on" if check else "off",
        lines_in_other_language=switched if check else 0,
    )
    return original, language, probability
