"""
Load source documents for the tools (boilerplate).

A `source` string can be:
  - a Google Doc / Google Sheet link (must be shared "Anyone with the link")
  - a file name inside ./data   (e.g. "sample_plan.csv")
  - the raw content itself      (pasted text or CSV)

Security note — this agent will be PUBLIC (UI + MCP), so anyone can pass any
string here. Two guards:
  - Local files: only inside ./data, so nobody can read ".env" or "/etc/passwd".
  - URLs: only Google Docs/Sheets, so the server can't be used to fetch
    arbitrary URLs (e.g. internal cloud metadata endpoints: "SSRF").
"""

import csv
import io
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DATA_DIR = (Path(__file__).parent / "data").resolve()
MAX_CHARS = 200_000
MAX_ROWS = 500

_GDOC = re.compile(r"^https://docs\.google\.com/document/d/([\w-]+)")
_GSHEET = re.compile(r"^https://docs\.google\.com/spreadsheets/d/([\w-]+)")
_GID = re.compile(r"[#&?]gid=(\d+)")
_FILE_EXTS = (".md", ".txt", ".csv")


class SourceError(ValueError):
    """Bad source. The message is written for the model to read and act on."""


def _fetch(url: str) -> str:
    req = Request(url, headers={"User-Agent": "tpm-agent"})
    try:
        with urlopen(req, timeout=15) as resp:
            ctype = resp.headers.get("Content-Type", "")
            body = resp.read(MAX_CHARS * 4).decode("utf-8", errors="replace")
    except HTTPError as e:
        raise SourceError(
            f"Google returned HTTP {e.code}. Make sure the file is shared as "
            "'Anyone with the link → Viewer', or paste the content instead."
        ) from e
    except URLError as e:
        raise SourceError(f"Could not reach Google: {e.reason}") from e
    if "text/html" in ctype:
        # Private docs redirect to a sign-in page instead of erroring.
        raise SourceError(
            "Google returned a sign-in page, so the file isn't publicly shared. "
            "Share it as 'Anyone with the link → Viewer', or paste the content."
        )
    return body


def _looks_like_filename(s: str) -> bool:
    return "\n" not in s and len(s) < 200 and s.lower().endswith(_FILE_EXTS)


def _read_local(name: str) -> str:
    name = name.removeprefix("data/")
    path = (DATA_DIR / name).resolve()
    if not path.is_relative_to(DATA_DIR) or not path.is_file():
        available = sorted(p.name for p in DATA_DIR.glob("*") if p.is_file())
        raise SourceError(f"No file {name!r} in data/. Available: {available}")
    return path.read_text(encoding="utf-8", errors="replace")


def load_text(source: str) -> str:
    """Business case → plain text."""
    s = source.strip()
    if not s:
        raise SourceError("Empty source. Pass text, a Google Doc link, or a file in data/.")
    if m := _GDOC.match(s):
        text = _fetch(f"https://docs.google.com/document/d/{m[1]}/export?format=txt")
    elif s.startswith(("http://", "https://")):
        raise SourceError("Only Google Docs links are supported. Paste other content as text.")
    elif _looks_like_filename(s):
        text = _read_local(s)
    else:
        text = s
    return text[:MAX_CHARS]


def load_csv_rows(source: str) -> list[dict[str, str]]:
    """Project plan → list of row dicts with normalised headers
    ("Start Date" → "start_date")."""
    s = source.strip()
    if not s:
        raise SourceError("Empty source. Pass CSV text, a Google Sheets link, or a CSV in data/.")
    if m := _GSHEET.match(s):
        gid = g[1] if (g := _GID.search(s)) else "0"
        text = _fetch(
            f"https://docs.google.com/spreadsheets/d/{m[1]}/export?format=csv&gid={gid}"
        )
    elif s.startswith(("http://", "https://")):
        raise SourceError("Only Google Sheets links are supported. Paste the CSV as text.")
    elif _looks_like_filename(s):
        text = _read_local(s)
    else:
        text = s

    reader = csv.DictReader(io.StringIO(text[:MAX_CHARS]))
    if not reader.fieldnames:
        raise SourceError("CSV has no header row.")
    rows = []
    for raw in reader:
        row = {
            (k or "").strip().lower().replace(" ", "_"): (v or "").strip()
            for k, v in raw.items()
        }
        if any(row.values()):  # skip blank lines
            rows.append(row)
    if not rows:
        raise SourceError("CSV has a header but no rows.")
    return rows[:MAX_ROWS]
