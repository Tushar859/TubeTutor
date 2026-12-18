"""YouTube link -> video ID -> plain-text transcript.

No Streamlit and no LLM here: plain Python, so it is easy to test on its own.
Every problem is raised as ValueError("message for the user"), so the UI only
needs one `except ValueError` to show a friendly error.
"""

import os
import re
from urllib.parse import parse_qs, urlparse

import requests
from requests.exceptions import RequestException
from youtube_transcript_api import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeTranscriptApi,
)
from youtube_transcript_api.proxies import WebshareProxyConfig

# Imported for its side effect too: config.py runs load_dotenv(), so the proxy
# settings below can come from .env locally or from Streamlit Secrets online.
from config import MAX_VIDEO_SECONDS

# A YouTube video ID is always exactly 11 characters from this set.
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")

YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
SHORT_HOSTS = {"youtu.be", "www.youtu.be"}

# Tried in this order. English captions often use regional codes (en-US,
# en-IN...), so we list those too; Hindi is the fallback.
LANGUAGES = ["en", "en-US", "en-GB", "en-IN", "hi", "hi-IN"]


def extract_video_id(url: str) -> str:
    """Return the 11-character video ID from a watch / youtu.be / shorts link."""
    url = url.strip()
    if not url:
        raise ValueError("Please paste a YouTube link.")

    # urlparse needs a scheme to find the host, so "youtu.be/abc" -> "https://youtu.be/abc".
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    candidate = None
    if host in SHORT_HOSTS and path_parts:
        # https://youtu.be/<id>?si=...
        candidate = path_parts[0]
    elif host in YOUTUBE_HOSTS:
        if parsed.path == "/watch":
            # https://www.youtube.com/watch?v=<id>&t=30s -> parse_qs ignores the extras
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] == "shorts":
            # https://www.youtube.com/shorts/<id>
            candidate = path_parts[1]

    if candidate and VIDEO_ID_PATTERN.match(candidate):
        return candidate
    raise ValueError(
        "That doesn't look like a YouTube video link. "
        "Use a youtube.com/watch?v=..., youtu.be/... or youtube.com/shorts/... link."
    )


def clean_text(text: str) -> str:
    """Make caption text read like normal prose."""
    text = re.sub(r"\[[^\]]*\]", " ", text)  # drop tags like [Music], [Applause]
    text = text.replace(">>", " ")  # speaker-change markers in some captions
    text = re.sub(r"[♪♫]", " ", text)  # music-note symbols in song captions
    return re.sub(r"\s+", " ", text).strip()  # newlines + repeated spaces -> one space


def format_duration(seconds: float) -> str:
    """7384 -> '2h 03m', 754 -> '12m 34s'."""
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {secs:02d}s"


def make_transcript_api() -> YouTubeTranscriptApi:
    """Plain client locally; through a Webshare proxy when its login is set.

    YouTube blocks most cloud-server IPs (like Streamlit Cloud's), so the
    hosted app sends transcript requests through rotating residential IPs.
    On your own computer the two settings stay empty and nothing changes.
    """
    username = os.getenv("WEBSHARE_PROXY_USERNAME", "").strip()
    password = os.getenv("WEBSHARE_PROXY_PASSWORD", "").strip()
    if username and password:
        return YouTubeTranscriptApi(
            proxy_config=WebshareProxyConfig(proxy_username=username, proxy_password=password)
        )
    return YouTubeTranscriptApi()


def fetch_transcript(video_id: str) -> dict:
    """Download the transcript and return its text plus some facts about it.

    Returns: {"text", "word_count", "duration_seconds", "language", "is_generated"}
    """
    try:
        fetched = make_transcript_api().fetch(video_id, languages=LANGUAGES)
    # Order matters: specific errors first, the general fallback last.
    except TranscriptsDisabled:
        raise ValueError("Captions are disabled for this video, so there's no transcript.")
    except NoTranscriptFound:
        raise ValueError("No English or Hindi transcript found for this video.")
    except (VideoUnavailable, InvalidVideoId):
        raise ValueError("This video is unavailable (private, deleted, or region-locked).")
    except AgeRestricted:
        raise ValueError("This video is age-restricted, so its transcript can't be fetched.")
    except VideoUnplayable:
        raise ValueError("This video can't be played (it may be a members-only or upcoming video).")
    except RequestBlocked:
        raise ValueError("YouTube blocked the request. Wait a few minutes and try again.")
    except (CouldNotRetrieveTranscript, RequestException):
        raise ValueError("Couldn't reach YouTube (network problem). Check your internet and try again.")

    snippets = fetched.snippets
    if not snippets:
        raise ValueError("The transcript is empty.")

    # The video length isn't in the transcript directly, but the last caption
    # tells us when the talking ends - close enough for a length limit.
    duration = snippets[-1].start + snippets[-1].duration
    if duration > MAX_VIDEO_SECONDS:
        raise ValueError(
            f"This video is {format_duration(duration)} long; the limit is "
            f"{format_duration(MAX_VIDEO_SECONDS)}."
        )

    text = clean_text(" ".join(snippet.text for snippet in snippets))
    if not text:
        raise ValueError("The transcript is empty.")

    return {
        "text": text,
        "word_count": len(text.split()),
        "duration_seconds": duration,
        "language": fetched.language,  # e.g. "Hindi (auto-generated)"
        "is_generated": fetched.is_generated,
    }


def fetch_video_info(video_id: str) -> dict:
    """Title and channel name via YouTube's public oEmbed endpoint (no API key).

    Purely cosmetic, so any failure just returns a generic title instead of
    raising - the app works the same without it.
    """
    try:
        response = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        response.raise_for_status()
        data = response.json()
        return {"title": data.get("title") or "YouTube video", "channel": data.get("author_name", "")}
    except (RequestException, ValueError):  # network error, bad status, or bad JSON
        return {"title": "YouTube video", "channel": ""}
