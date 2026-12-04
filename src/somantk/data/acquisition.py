"""Budget-enforced HTTP Range TAR indexer and selective member extractor.

Supports random-access TAR header jumping over uncompressed POSIX/ustar
WebDataset `.tar` archives hosted on HTTP Range-capable CDNs (e.g. HF Hub),
with strict production safeguards:
  - Requires HTTP 206 Partial Content for every Range request (rejects 200 OK
    full-archive responses via streaming BEFORE reading the body).
  - Validates `Content-Range` bounds and exact response byte length.
  - Enforces atomic in-flight byte reservations across concurrent workers.
  - Tracks per-reader `bytes_transferred` independently of shared ledgers.
  - Settles and persists actual bytes received even on interrupted streams.
"""

from __future__ import annotations

import re
import tarfile
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

DEFAULT_MAX_TRANSFER_BYTES = 6 * 1024**3  # Hard 6 GiB limit for Phase 1B smoke test
CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$")


class BudgetExceededError(RuntimeError):
    """Raised before issuing a transfer that would exceed the configured byte budget."""


class TarMemberEntry(BaseModel):
    """Indexed byte-offset entry for a single member inside an uncompressed TAR archive."""

    name: str
    size: int
    header_offset: int
    data_offset: int
    member_type: str


class AcquisitionTelemetry(BaseModel):
    """Exact accounting separating archive size, network transfer, payload, and disk usage."""

    remote_url: str
    resolved_host: str
    archive_total_bytes: int
    accept_ranges: bool
    is_uncompressed_ustar: bool
    budget_limit_bytes: int
    network_bytes_transferred: int
    selected_payload_bytes: int
    peak_local_bytes: int
    members_indexed: int
    members_extracted: int
    header_requests: int
    payload_requests: int
    extracted_files: list[str] = Field(default_factory=list)


class TransferBudget:
    """Thread-safe hard byte-transfer budget with atomic in-flight reservations."""

    def __init__(self, max_bytes: int = DEFAULT_MAX_TRANSFER_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        self.max_bytes = int(max_bytes)
        self.transferred_bytes = 0
        self.in_flight_bytes = 0
        self._lock = threading.Lock()

    @property
    def remaining_bytes(self) -> int:
        with self._lock:
            return max(0, self.max_bytes - self.transferred_bytes - self.in_flight_bytes)

    def reserve(self, planned_bytes: int, context: str = "") -> None:
        """Check capacity without holding an in-flight lock (legacy/single-thread helper)."""
        if planned_bytes < 0:
            raise ValueError("planned_bytes must be non-negative")
        with self._lock:
            projected = self.transferred_bytes + self.in_flight_bytes + planned_bytes
            if projected > self.max_bytes:
                raise BudgetExceededError(
                    f"Transfer of {planned_bytes:,} bytes ({context}) would push projected "
                    f"transfer to {projected:,} bytes, exceeding hard budget of "
                    f"{self.max_bytes:,} bytes ({self.max_bytes / 1024**3:.2f} GiB)."
                )

    def record(self, actual_bytes: int) -> None:
        """Record actual bytes received (legacy/single-thread helper)."""
        with self._lock:
            self.transferred_bytes += int(actual_bytes)
            if self.transferred_bytes > self.max_bytes:
                raise BudgetExceededError(
                    f"Cumulative transfer {self.transferred_bytes:,} bytes exceeded "
                    f"hard budget of {self.max_bytes:,} bytes."
                )

    def reserve_in_flight(self, planned_bytes: int, context: str = "") -> int:
        """Atomically reserve `planned_bytes` across concurrent workers."""
        if planned_bytes < 0:
            raise ValueError("planned_bytes must be non-negative")
        with self._lock:
            projected = self.transferred_bytes + self.in_flight_bytes + planned_bytes
            if projected > self.max_bytes:
                raise BudgetExceededError(
                    f"Atomic reservation of {planned_bytes:,} bytes ({context}) would push "
                    f"in-flight + cumulative total to {projected:,} bytes, exceeding hard "
                    f"budget of {self.max_bytes:,} bytes ({self.max_bytes / 1024**3:.2f} GiB)."
                )
            self.in_flight_bytes += int(planned_bytes)
            return int(planned_bytes)

    def settle_in_flight(self, reserved_bytes: int, actual_bytes: int) -> None:
        """Release `reserved_bytes` and commit `actual_bytes` atomically."""
        with self._lock:
            self.in_flight_bytes = max(0, self.in_flight_bytes - int(reserved_bytes))
            self.transferred_bytes += int(actual_bytes)
            if self.transferred_bytes > self.max_bytes:
                raise BudgetExceededError(
                    f"Cumulative transfer {self.transferred_bytes:,} bytes exceeded "
                    f"hard budget of {self.max_bytes:,} bytes."
                )

    @contextmanager
    def atomic_reservation(self, planned_bytes: int, context: str = ""):
        """Context manager guaranteeing in-flight release and exact byte settlement even on error."""
        reserved = self.reserve_in_flight(planned_bytes, context=context)
        tracker = {"actual": 0}
        try:
            yield tracker
        finally:
            self.settle_in_flight(reserved, tracker["actual"])


def _validate_content_range(
    header_val: str | None,
    expected_start: int,
    expected_end: int,
) -> None:
    if not header_val:
        raise RuntimeError(
            f"Missing Content-Range header on HTTP 206 response for bytes={expected_start}-{expected_end}"
        )
    match = CONTENT_RANGE_RE.match(header_val.strip())
    if not match:
        raise RuntimeError(f"Malformed Content-Range header: {header_val!r}")
    rs, re_val = int(match.group(1)), int(match.group(2))
    if rs != expected_start or re_val != expected_end:
        raise RuntimeError(
            f"Content-Range mismatch: expected bytes {expected_start}-{expected_end}, "
            f"got {header_val!r}"
        )


def _parse_pax_header(payload: bytes) -> dict[str, str]:
    """Parse POSIX.1-2001 PAX extended header records (`<len> <key>=<value>\\n`)."""
    result: dict[str, str] = {}
    pos = 0
    n = len(payload)
    while pos < n:
        space = payload.find(b" ", pos)
        if space == -1:
            break
        try:
            rec_len = int(payload[pos:space].decode("ascii"))
        except ValueError:
            break
        if rec_len <= 0 or pos + rec_len > n:
            break
        record = payload[space + 1 : pos + rec_len].rstrip(b"\n")
        if b"=" in record:
            k, v = record.split(b"=", 1)
            result[k.decode("utf-8", errors="replace")] = v.decode("utf-8", errors="replace")
        pos += rec_len
    return result


def _round_up_512(size: int) -> int:
    return ((size + 511) // 512) * 512


class RemoteTarRangeReader:
    """HTTP Range-based TAR reader that walks headers without downloading skipped payloads."""

    def __init__(
        self,
        url: str,
        budget: TransferBudget | None = None,
        headers: dict[str, str] | None = None,
        range_fetch_fn: Callable[[str, int, int], bytes] | None = None,
        probe_fn: Callable[[str], tuple[str, int, bool]] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.budget = budget or TransferBudget()
        self.extra_headers = dict(headers or {})
        self._range_fetch_fn = range_fetch_fn
        self._probe_fn = probe_fn
        self._external_client = client is not None
        self._client: httpx.Client | None = client

        self.resolved_url: str = url
        self.resolved_host: str = ""
        self.archive_total_bytes: int = 0
        self.accept_ranges: bool = False
        self.is_uncompressed_ustar: bool = False
        self.header_requests: int = 0
        self.payload_requests: int = 0
        # Per-reader byte counter (isolated from concurrent readers sharing a global ledger!)
        self.bytes_transferred: int = 0

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                follow_redirects=True,
                timeout=30.0,
                headers=self.extra_headers,
            )
        return self._client

    def close(self) -> None:
        if self._client is not None and not self._external_client:
            self._client.close()
            self._client = None

    def __enter__(self) -> RemoteTarRangeReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def probe(self) -> tuple[str, int, bool]:
        """Resolve redirects and verify archive size and HTTP Range support (0 payload bytes)."""
        if self._probe_fn is not None:
            resolved_url, total_size, accept_ranges = self._probe_fn(self.url)
        else:
            resp = self._get_client().head(self.url)
            resp.raise_for_status()
            resolved_url = str(resp.url)
            total_size = int(resp.headers.get("content-length", 0))
            accept_ranges = resp.headers.get("accept-ranges", "").lower() == "bytes"

        self.resolved_url = resolved_url
        parts = resolved_url.split("/")
        self.resolved_host = parts[2] if len(parts) > 2 else "local"
        self.archive_total_bytes = total_size
        self.accept_ranges = accept_ranges
        return resolved_url, total_size, accept_ranges

    def fetch_range(self, start: int, end_inclusive: int, *, is_header: bool = False) -> bytes:
        """Fetch an exact inclusive byte range via streaming HTTP 206 with atomic reservation."""
        expected_len = end_inclusive - start + 1
        if expected_len <= 0:
            raise ValueError(f"Invalid byte range {start}-{end_inclusive}")

        with self.budget.atomic_reservation(
            expected_len, context=f"range {start}-{end_inclusive}"
        ) as tracker:
            if self._range_fetch_fn is not None:
                data = self._range_fetch_fn(self.resolved_url, start, end_inclusive)
                tracker["actual"] = len(data)
                self.bytes_transferred += len(data)
                if len(data) != expected_len:
                    raise RuntimeError(
                        f"Range response length mismatch: expected {expected_len}, got {len(data)}"
                    )
            else:
                chunks: list[bytes] = []
                received = 0
                with self._get_client().stream(
                    "GET",
                    self.resolved_url,
                    headers={"Range": f"bytes={start}-{end_inclusive}"},
                ) as resp:
                    # Reject HTTP 200 (full archive) or any non-206 BEFORE reading body!
                    if resp.status_code != 206:
                        raise RuntimeError(
                            f"Expected HTTP 206 Partial Content for Range bytes={start}-{end_inclusive}, "
                            f"got HTTP {resp.status_code} (refusing to read body)."
                        )
                    _validate_content_range(resp.headers.get("content-range"), start, end_inclusive)
                    cl_header = resp.headers.get("content-length")
                    if cl_header is not None and int(cl_header) != expected_len:
                        raise RuntimeError(
                            f"Content-Length mismatch on HTTP 206: expected {expected_len}, "
                            f"got {cl_header}"
                        )
                    for chunk in resp.iter_raw():
                        received += len(chunk)
                        tracker["actual"] = received
                        self.bytes_transferred += len(chunk)
                        if received > expected_len:
                            raise RuntimeError(
                                f"Streamed response exceeded expected range length "
                                f"({received} > {expected_len}); aborted stream."
                            )
                        chunks.append(chunk)
                if received != expected_len:
                    raise RuntimeError(
                        f"Truncated HTTP 206 response: expected {expected_len} bytes, got {received}"
                    )
                data = b"".join(chunks)

        if is_header:
            self.header_requests += 1
        else:
            self.payload_requests += 1
        return data

    def index_members(self, max_members: int | None = None) -> list[TarMemberEntry]:
        """Walk uncompressed TAR headers using 512-byte Range jumps, skipping member payloads."""
        if self.archive_total_bytes == 0:
            self.probe()
        if not self.accept_ranges:
            raise RuntimeError(
                f"Remote server for {self.url} does not advertise Accept-Ranges: bytes; "
                "random-access TAR header jumping is unavailable."
            )

        entries: list[TarMemberEntry] = []
        offset = 0
        pax_overrides: dict[str, str] = {}
        gnu_longname: str | None = None

        while offset + 512 <= self.archive_total_bytes:
            if max_members is not None and len(entries) >= max_members:
                break

            # Coalesce up to 3 TAR blocks (1,536 B) in one Range request so a PAX header
            # + its ~113 B payload + the following member's 512 B header resolve in 1 RTT!
            window_end = min(offset + 1535, self.archive_total_bytes - 1)
            window = self.fetch_range(offset, window_end, is_header=True)
            pos_in_win = 0

            while pos_in_win + 512 <= len(window):
                if max_members is not None and len(entries) >= max_members:
                    break
                cur_offset = offset + pos_in_win
                buf = window[pos_in_win : pos_in_win + 512]
                if buf == b"\x00" * 512:
                    return entries

                if cur_offset == 0:
                    magic = buf[257:263]
                    self.is_uncompressed_ustar = magic in (b"ustar\x00", b"ustar ")
                    if not self.is_uncompressed_ustar:
                        raise RuntimeError(
                            f"Archive is not uncompressed POSIX ustar TAR (magic={magic!r})."
                        )

                ti = tarfile.TarInfo.frombuf(buf, encoding="utf-8", errors="surrogateescape")
                data_offset = cur_offset + 512
                padded_size = _round_up_512(ti.size)

                if ti.type in (tarfile.XHDTYPE, tarfile.XGLTYPE):
                    if ti.size > 0:
                        if pos_in_win + 512 + ti.size <= len(window):
                            pax_payload = window[pos_in_win + 512 : pos_in_win + 512 + ti.size]
                        else:
                            pax_payload = self.fetch_range(
                                data_offset, data_offset + ti.size - 1, is_header=True
                            )
                        if ti.type == tarfile.XHDTYPE:
                            pax_overrides.update(_parse_pax_header(pax_payload))
                    pos_in_win += 512 + padded_size
                    continue

                if ti.type == tarfile.GNUTYPE_LONGNAME:
                    if ti.size > 0:
                        if pos_in_win + 512 + ti.size <= len(window):
                            name_bytes = window[pos_in_win + 512 : pos_in_win + 512 + ti.size]
                        else:
                            name_bytes = self.fetch_range(
                                data_offset, data_offset + ti.size - 1, is_header=True
                            )
                        gnu_longname = name_bytes.rstrip(b"\x00").decode("utf-8", errors="replace")
                    pos_in_win += 512 + padded_size
                    continue

                member_name = pax_overrides.get("path") or gnu_longname or ti.name
                member_size = int(pax_overrides["size"]) if "size" in pax_overrides else ti.size
                pax_overrides.clear()
                gnu_longname = None

                entries.append(
                    TarMemberEntry(
                        name=member_name,
                        size=member_size,
                        header_offset=cur_offset,
                        data_offset=data_offset,
                        member_type=ti.type.decode("ascii", errors="replace"),
                    )
                )
                next_offset = data_offset + _round_up_512(member_size)
                if next_offset - offset + 512 <= len(window):
                    pos_in_win = next_offset - offset
                else:
                    offset = next_offset
                    break
            else:
                offset += pos_in_win

        return entries

    def extract_matching_members(
        self,
        entries: list[TarMemberEntry],
        output_dir: Path,
        allowed_suffixes: tuple[str, ...],
    ) -> AcquisitionTelemetry:
        """Selectively fetch only TAR members matching `allowed_suffixes`."""
        output_dir.mkdir(parents=True, exist_ok=True)
        selected_payload_bytes = 0
        peak_local_bytes = 0
        extracted_files: list[str] = []

        for entry in entries:
            if not entry.name.endswith(allowed_suffixes):
                continue
            if entry.size == 0:
                payload = b""
            else:
                payload = self.fetch_range(
                    entry.data_offset,
                    entry.data_offset + entry.size - 1,
                    is_header=False,
                )
            safe_name = Path(entry.name).name
            out_path = output_dir / safe_name
            out_path.write_bytes(payload)
            selected_payload_bytes += len(payload)
            peak_local_bytes += len(payload)
            extracted_files.append(str(out_path))

        return AcquisitionTelemetry(
            remote_url=self.url,
            resolved_host=self.resolved_host,
            archive_total_bytes=self.archive_total_bytes,
            accept_ranges=self.accept_ranges,
            is_uncompressed_ustar=self.is_uncompressed_ustar,
            budget_limit_bytes=self.budget.max_bytes,
            network_bytes_transferred=self.bytes_transferred,
            selected_payload_bytes=selected_payload_bytes,
            peak_local_bytes=peak_local_bytes,
            members_indexed=len(entries),
            members_extracted=len(extracted_files),
            header_requests=self.header_requests,
            payload_requests=self.payload_requests,
            extracted_files=extracted_files,
        )
