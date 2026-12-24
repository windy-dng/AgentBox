"""Input format checks shared by the upload API and local analysis client."""

import io
import re
import zipfile

from agentbox.errors import BoxError
from agentbox.queue.checkpoint import file_names


def validate_dataset(path: str, data: bytes) -> None:
    if not data:
        raise BoxError("EMPTY_FILE", "No input data")
    if (
        file_names([path])[0] != path
        or len(path) > 180
        or re.fullmatch(r"(con|prn|aux|nul|com[0-9]|lpt[0-9])", path.partition(".")[0], re.I)
    ):
        raise BoxError("INVALID_PATH", "Expected a plain dataset filename")
    if path.lower().endswith(".xlsx") and not data.startswith(b"PK\x03\x04"):
        raise BoxError("INVALID_FILE", "Expected XLSX")
    if path.lower().endswith(".csv") and b"\x00" in data:
        raise BoxError("INVALID_FILE", "Expected text CSV")
    if path.lower().endswith(".xlsx"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as book:
                if (
                    "xl/workbook.xml" not in book.namelist()
                    or len(book.infolist()) > 4096
                    or sum(e.file_size for e in book.infolist()) > 128 * 1024 * 1024
                ):
                    raise BoxError("INVALID_FILE", "Invalid or oversized XLSX workbook")
        except zipfile.BadZipFile as exc:
            raise BoxError("INVALID_FILE", "Malformed XLSX") from exc
