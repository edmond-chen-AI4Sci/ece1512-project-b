"""Byte accounting for the reported baseline JPEG profile."""

from collections import Counter
import re

SOF0, DHT, SOI, EOI, SOS, DQT = 0xC0, 0xC4, 0xD8, 0xD9, 0xDA, 0xDB
META = {*range(0xE0, 0xF0), 0xFE}
MARKER = re.compile(rb"\xff+(?![\xff\x00])")


def split_baseline(stream, height, width):
    """Return the actual marker slices and stored scan for this encoder profile.

    The project emits one 8-bit, 3-component 4:4:4 baseline sequential scan
    without restart intervals or trailing bytes. Reject other profiles so
    accounting never quietly omits a second scan or any unknown bytes.
    """
    if stream[:2] != b"\xff\xd8":
        raise ValueError("Missing JPEG SOI")
    segments = [(SOI, stream[:2])]
    pos = 2
    while pos < len(stream):
        marker = MARKER.match(stream, pos)
        if marker is None:
            raise ValueError(f"Expected a marker at byte {pos}")
        code = stream[marker.end()]
        start = marker.end() + 1
        if code not in {SOF0, DHT, SOS, DQT, *META}:
            raise ValueError(f"Unexpected marker 0x{code:02x}")
        size = int.from_bytes(stream[start:start + 2], "big")
        end = start + size
        if size < 2 or end > len(stream):
            raise ValueError(f"Bad marker segment length at byte {pos}")
        segments.append((code, stream[pos:end]))
        if code == SOF0:
            payload = stream[start + 2:end]
            if (len(payload) != 15 or payload[0] != 8
                    or int.from_bytes(payload[1:3], "big") != height
                    or int.from_bytes(payload[3:5], "big") != width
                    or payload[5] != 3 or list(payload[7::3]) != [0x11] * 3):
                raise ValueError("Expected an 8-bit RGB input encoded with 4:4:4 sampling")
        if code == SOS:
            scan_end = MARKER.search(stream, end)
            if scan_end is None or stream[scan_end.start():] != b"\xff\xd9":
                raise ValueError("Expected one scan without restart markers and a terminal EOI")
            scan = stream[end:scan_end.start()]
            if not scan or sum(c == SOF0 for c, _ in segments) != 1:
                raise ValueError("Missing frame header or scan")
            segments.append((EOI, stream[scan_end.start():]))
            return segments, scan
        pos = end
    raise ValueError("No JPEG scan found")


def marker_account(segments, scan):
    groups = Counter()
    for marker, data in segments:
        if marker in META:
            groups["app_com_bytes"] += len(data)
        groups[f"{marker:02x}"] += len(data)
    return dict(
        soi_eoi_bytes=groups["d8"] + groups["d9"],
        app_com_bytes=groups["app_com_bytes"],
        frame_bytes=groups["c0"], sos_bytes=groups["da"],
        dqt_bytes=groups["db"], dht_bytes=groups["c4"],
        scan_bytes=len(scan),
    )


def table_blob(segments, marker):
    return b"".join(data for code, data in segments if code == marker)
