"""Optional, read-only adapter for the two local AJILE12 day-3 range caches.

This module is unnecessary if all NWB files are present. A missing block is
an error. It must never be interpreted as a missing trial or a zero signal.
"""
import bisect
import hashlib
import io
import json
import sqlite3


class CachedRanges(io.RawIOBase):
    def __init__(self, project, subject):
        super().__init__()
        base = project / "premovement/dynamics/multi"
        extra = project / "BME2136_figures/onset/cross_subject"
        asset = json.loads((base / "dandi.json").read_text(encoding="utf-8"))[subject]
        self.subject, self.size, self.pos = subject, asset["size"], 0
        self.db = sqlite3.connect(":memory:", uri=True)
        self.blocks = {}
        self.last = (-1, b"")
        for alias, path, table in [
            ("old", base / subject / "ranges.sqlite", "blocks"),
            ("new", extra / subject / "additional.sqlite", "extra"),
        ]:
            self.db.execute(f"ATTACH DATABASE ? AS {alias}", (path.resolve().as_uri()+"?mode=ro",))
            if self.db.execute(f"SELECT asset FROM {alias}.source").fetchall() != [(asset["asset_id"],)]:
                raise ValueError(f"Wrong asset in {path}")
            name = f"{alias}.{table}"
            for pos, size in self.db.execute(f"SELECT pos,n FROM {name}"):
                if pos not in self.blocks or size > self.blocks[pos][0]:
                    self.blocks[pos] = size, name
        self.starts = sorted(self.blocks)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = int((0, self.pos, self.size)[whence] + offset)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, target):
        a, b = self.pos, self.pos + len(target)
        start, data = self.last
        if not start <= a <= b <= start + len(data):
            for i in range(bisect.bisect_right(self.starts, a)-1, -1, -1):
                start = self.starts[i]
                size, table = self.blocks[start]
                if start + size >= b:
                    digest, data = self.db.execute(
                        f"SELECT sha,data FROM {table} WHERE pos=?", (start,)
                    ).fetchone()
                    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                        raise OSError(f"Damaged block at {start} for {self.subject}")
                    self.last = start, data
                    break
            else:
                raise OSError(f"Missing range [{a}, {b}) for {self.subject}. Supply the full NWB.")
        target[:] = data[a-start:b-start]
        self.pos = b
        return len(target)

    def close(self):
        if hasattr(self, "db"):
            self.db.close()
        super().close()
