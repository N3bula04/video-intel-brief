"""Resolve local media or download public HTTP(S) media."""
import re
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit


def safe_slug(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")[:70].rstrip("-") or "video"


def http_url(value: str) -> bool:
    if re.search(r"[\x00-\x20\x7f\\]", value):
        return False
    try:
        parts = urlsplit(value)
        return (
            parts.scheme in {"http", "https"} and bool(parts.hostname)
            and parts.username is None and parts.password is None
        )
    except ValueError:
        return False


def download_options(directory: Path, max_height: int = 480) -> dict:
    height = f"[height<={max_height}]"
    width = f"[width<={max_height}]"
    return {
        "format": (
            f"bestvideo{height}+bestaudio/bestvideo{width}+bestaudio/"
            f"best{height}/best{width}/bestvideo{height}/bestvideo{width}/"
            "worst/worstvideo+bestaudio/best"
        ),
        "outtmpl": str(directory / "source.%(ext)s"),
        "noplaylist": True,
        "playlist_items": "1",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "cachedir": False,
        "enable_file_urls": False,
    }


def source_page_url(value):
    if not http_url(value) or "__youtubedl_smuggle" in unquote(value).casefold():
        raise ValueError("Provide an HTTP(S) source page URL without download metadata.")
    return value


def fetch(source: str, directory: Path, max_height: int = 480, *, source_url=None):
    if source_url is not None:
        source_page_url(source_url)
    local = Path(source)
    try:
        if local.is_file():
            return local.resolve(), {"title": local.stem, "url": source_url, "uploader": None,
                                     "license": None}
    except OSError:
        pass
    if not http_url(source):
        if re.match(r"^[a-z][a-z0-9+.-]*:", source, re.I) and not re.match(r"^[a-z]:[\\/]", source, re.I):
            raise ValueError("Only HTTP(S) URLs without credentials are supported.")
        raise ValueError("Provide an existing local file or a public HTTP(S) URL.")

    if source_url is not None:
        raise ValueError("--source-url requires a local media file.")
    source_page_url(source)

    from yt_dlp import YoutubeDL

    with YoutubeDL(download_options(directory, max_height)) as downloader:
        info = downloader.extract_info(source, download=False, process=False)
        if info.get("_type") in {"playlist", "multi_video"}:
            raise ValueError("Provide a URL for a single video.")
        info = downloader.process_ie_result(info, download=True)
        if info.get("_type") in {"playlist", "multi_video"}:
            raise ValueError("Provide a URL for a single video.")
        downloads = info.get("requested_downloads") or [info]
        path = Path(downloads[0].get("filepath") or downloader.prepare_filename(info))
    if not path.is_file() or path.resolve().parent != directory.resolve():
        raise ValueError("The downloader did not produce a video file.")
    title = str(info.get("title") or "Video")
    renamed = path.with_stem(f"source-{safe_slug(title)}")
    path.rename(renamed)
    return renamed, {
        "title": title,
        "url": source,
        "uploader": info.get("uploader"),
        **({"description": info["description"]} if info.get("description") else {}),
        "license": info.get("license"),
    }
