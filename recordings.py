"""Read only the AJILE12 NWB fields used in this analysis."""
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def table(group):
    """NWB DynamicTable: ignore HDF5 object-reference columns."""
    data = {}
    for key, col in group.items():
        if not isinstance(col, h5py.Dataset) or col.ndim != 1 or h5py.check_dtype(ref=col.dtype):
            continue
        a = col[:]
        if a.dtype.kind in "OS":
            a = [x.decode() if isinstance(x, bytes) else str(x) for x in a]
        data[key] = a
    return pd.DataFrame(data)


class Recording:
    def __init__(self, file):
        self.f = file
        self.e = file["acquisition/ElectricalSeries"]
        self.fs = float(self.e["starting_time"].attrs["rate"])
        self.t0 = float(self.e["starting_time"][()])
        if (self.fs, self.t0) != (500, 0):
            raise ValueError("Expected AJILE12 ECoG at 500 Hz starting at t=0")
        self.duration = len(self.e["data"]) / self.fs
        self.electrodes = table(file["general/extracellular_ephys/electrodes"])
        # NWB data columns index rows of the electrode table, not electrode IDs.
        self.rows = self.e["electrodes"][:].astype(int)
        self.channels = np.flatnonzero(self.electrodes.good.to_numpy()[self.rows])
        self.reaches = table(file["intervals/reaches"])
        self.epochs = table(file["intervals/epochs"])

    def usable(self, start, stop):
        """Require a fully annotated awake interval, with no blocklisted samples."""
        if start < self.t0 or stop > self.t0 + self.duration or start >= stop:
            return False
        e = self.epochs
        hit = e[(e.start_time < stop) & (e.stop_time > start)]
        if hit.empty or hit.labels.str.contains("Blocklist|Sleep/rest|^$").any():
            return False
        cursor = start
        for row in hit.sort_values("start_time").itertuples():
            if row.start_time > cursor + .001:
                return False
            cursor = max(cursor, row.stop_time)
        return cursor >= stop

    def epoch(self, anchor, channels):
        """Return microvolts, time × channels, from −3.5 s to +2 s."""
        z = int(np.ceil(anchor * self.fs - 1e-6))
        d = self.e["data"]
        scale = np.full(len(channels), float(d.attrs.get("conversion", 1)) * 1e6)
        if "channel_conversion" in self.e:
            scale *= self.e["channel_conversion"][:][channels]
        offset = float(d.attrs.get("offset", 0)) * 1e6
        order = np.argsort(channels)
        x = d[z-1750:z+1000, channels[order]][:, np.argsort(order)]
        return x.astype(float) * scale + offset


def locate(folder, subject, day):
    sub = "sub-" + subject[1:]
    name = f"{sub}_ses-{day}_behavior+ecephys.nwb"
    for parent in (Path(folder), Path(folder) / sub):
        if (parent / name).is_file():
            return parent / name
    raise FileNotFoundError(f"Missing {name} in {folder}")


@contextmanager
def recording(folder, subject, day, project=None):
    """Open a full NWB, or read existing day-3 byte ranges in the local project."""
    try:
        path = locate(folder, subject, day)
    except FileNotFoundError:
        if project is None or subject == "P01" or day != 3:
            raise
        from cached_ranges import CachedRanges
        stream = CachedRanges(project, subject)
    else:
        stream = path.open("rb")
    with stream, h5py.File(stream, "r", rdcc_nbytes=96*1024**2, rdcc_nslots=2003) as file:
        yield Recording(file)
