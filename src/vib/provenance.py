"""Record where the analysed file came from and what it is, for the evidence trail.

The provenance block answers four questions an analyst is asked about any
piece of media: which exact file was analysed (SHA-256 and size), where it
came from (URL or local file), when it was collected and analysed (UTC), and
what the file says about itself (container and stream metadata). Container
dates and encoder tags are written by whatever made the file, so they are
reported as the file's claims, not as facts.
"""
import hashlib
import json
from subprocess import CalledProcessError, run
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

NOTE = ("The SHA-256 identifies this exact file. A re-encoded or re-uploaded copy of the same "
        "video will hash differently. Container dates and encoder tags are written by the "
        "software that made the file and can be missing, wrong or edited.")
# Location tags are left out on purpose: they can place a private person.
TAGS = ("creation_time", "encoder", "major_brand", "handler_name")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path, chunk_size=1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tool_version() -> str:
    try:
        return f"vib {version('vib')}"
    except PackageNotFoundError:
        return "vib (version unknown)"


def probe(path: Path) -> dict:
    """Return the container and stream facts that ffprobe reports, or {} if it cannot."""
    try:
        result = run(
            ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        )
        data = json.loads(result.stdout)
    except (OSError, CalledProcessError, json.JSONDecodeError):
        return {}
    container = data.get("format", {})
    tags = container.get("tags", {})
    streams = []
    for stream in data.get("streams", []):
        kind = stream.get("codec_type")
        row = {"type": kind, "codec": stream.get("codec_name")}
        if kind == "video":
            row.update(width=stream.get("width"), height=stream.get("height"),
                       frame_rate=_rate(stream.get("avg_frame_rate")))
        elif kind == "audio":
            row.update(sample_rate=_int(stream.get("sample_rate")), channels=stream.get("channels"))
        if stream_time := stream.get("tags", {}).get("creation_time"):
            row["creation_time"] = stream_time
        streams.append(row)
    return {
        "container": container.get("format_long_name") or container.get("format_name"),
        "bit_rate": _int(container.get("bit_rate")),
        "container_tags": {key: str(tags[key]) for key in TAGS if tags.get(key)},
        "streams": streams,
    }


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _rate(value):
    try:
        top, bottom = (int(part) for part in str(value).split("/"))
        return round(top / bottom, 3) if bottom else None
    except ValueError:
        return None


def media_provenance(media: Path, *, url=None, collected_at=None, analysed_at=None) -> dict:
    """Describe the analysed file. Only the file name is kept, never its local folder."""
    media = Path(media)
    try:
        size, sha256 = media.stat().st_size, sha256_file(media)
    except OSError:
        size = sha256 = None
    return {
        "acquisition": "downloaded from a public URL" if url else "local file supplied by the analyst",
        "file_name": media.name,
        "size_bytes": size,
        "sha256": sha256,
        "collected_at": collected_at,
        "analysed_at": analysed_at or utc_now(),
        "tool": tool_version(),
        **probe(media),
        "note": NOTE,
    }


def provenance_rows(provenance: dict) -> list[tuple[str, str]]:
    """Flatten the provenance block into label and value pairs for the reports."""
    if not provenance:
        return []
    rows = [
        ("Acquisition", provenance.get("acquisition")),
        ("File", provenance.get("file_name")),
        ("Size", f'{provenance["size_bytes"]:,} bytes' if provenance.get("size_bytes") is not None else None),
        ("SHA-256", provenance.get("sha256")),
        ("Collected (UTC)", provenance.get("collected_at")),
        ("Analysed (UTC)", provenance.get("analysed_at")),
        ("Container", provenance.get("container")),
    ]
    for key, value in provenance.get("container_tags", {}).items():
        rows.append((f"File claims {key.replace('_', ' ')}", value))
    for stream in provenance.get("streams", []):
        if stream.get("type") == "video":
            rate = f' at {stream["frame_rate"]:g} fps' if stream.get("frame_rate") else ""
            rows.append(("Video stream", f'{stream.get("codec")} {stream.get("width")}×{stream.get("height")}{rate}'))
        elif stream.get("type") == "audio":
            rows.append(("Audio stream", f'{stream.get("codec")} {stream.get("sample_rate")} Hz, '
                                         f'{stream.get("channels")} channel(s)'))
    rows.append(("Tool", provenance.get("tool")))
    return [(label, str(value)) for label, value in rows if value not in (None, "")]
