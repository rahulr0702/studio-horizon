"""HTTP media delivery helpers.

Implements byte-range responses so browsers can seek in rendered clips and
source previews without downloading the entire file first.
"""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Iterator

from fastapi import HTTPException, Request, status
from fastapi.responses import StreamingResponse

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 256 * 1024


def _parse_range(header: str, file_size: int) -> tuple[int, int] | None:
    """Parse a single-range header. Returns inclusive (start, end)."""
    match = _RANGE_RE.match(header.strip())
    if match is None:
        return None

    raw_start, raw_end = match.groups()
    if not raw_start and not raw_end:
        return None

    if not raw_start:
        # Suffix range: bytes=-500 means the final 500 bytes.
        suffix = int(raw_end)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(raw_start)
        end = int(raw_end) if raw_end else file_size - 1

    if start >= file_size or start < 0 or end < start:
        return None
    return start, min(end, file_size - 1)


def _iter_file(path: Path, start: int, length: int) -> Iterator[bytes]:
    remaining = length
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def media_response(
    path: Path,
    request: Request,
    *,
    filename: str | None = None,
    download: bool = False,
    media_type: str | None = None,
) -> StreamingResponse:
    """Return a streaming file response with Range support."""
    try:
        path = path.resolve(strict=True)
    except (OSError, RuntimeError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media file not found",
        )

    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Media file not found",
        )

    file_size = path.stat().st_size
    guessed_type = media_type or mimetypes.guess_type(path.name)[0]
    content_type = guessed_type or "application/octet-stream"

    range_header = request.headers.get("range")
    if range_header:
        parsed = _parse_range(range_header, file_size)
        if parsed is None:
            raise HTTPException(
                status_code=status.HTTP_416_RANGE_NOT_SATISFIABLE,
                detail="Invalid range",
                headers={"Content-Range": f"bytes */{file_size}"},
            )
        start, end = parsed
        length = end - start + 1
        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(length),
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Cache-Control": "private, max-age=3600",
        }
        if filename:
            disposition = "attachment" if download else "inline"
            headers["Content-Disposition"] = (
                f'{disposition}; filename="{_ascii_filename(filename)}"'
            )
        return StreamingResponse(
            _iter_file(path, start, length),
            status_code=status.HTTP_206_PARTIAL_CONTENT,
            media_type=content_type,
            headers=headers,
        )

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Cache-Control": "private, max-age=3600",
    }
    if filename:
        disposition = "attachment" if download else "inline"
        headers["Content-Disposition"] = (
            f'{disposition}; filename="{_ascii_filename(filename)}"'
        )
    return StreamingResponse(
        _iter_file(path, 0, file_size),
        media_type=content_type,
        headers=headers,
    )


def _ascii_filename(name: str) -> str:
    """Keep Content-Disposition safe and ASCII-only."""
    cleaned = re.sub(r'[^A-Za-z0-9._ -]+', "_", name).strip(" .")
    return cleaned or "reeliq-media.mp4"
