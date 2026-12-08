"""Extract mono audio for Whisper."""
import json
import subprocess
from pathlib import Path


def extract_audio(media: Path, wav: Path) -> tuple[bool, float]:
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration:format=duration",
             "-of", "json", str(media)],
            capture_output=True, text=True, check=True,
        )
        metadata = json.loads(probe.stdout)
        streams = metadata.get("streams", [])
        durations = [metadata.get("format", {}).get("duration")]
        durations.extend(stream.get("duration") for stream in streams)
        duration = max((float(value) for value in durations if value not in {None, "N/A"}), default=0)
        if not any(stream["codec_type"] == "audio" for stream in streams):
            return False, duration
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(media),
             "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
            capture_output=True, check=True,
        )
    except FileNotFoundError:
        raise RuntimeError("Install FFmpeg and make ffmpeg and ffprobe available on PATH.") from None
    except subprocess.CalledProcessError:
        raise RuntimeError("FFmpeg could not read the video or extract its audio.") from None
    return True, duration
