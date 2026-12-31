"""Slide 2. Matched, baseline-corrected β power for reach and control epochs."""
import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal.windows import hann

REGIONS = ("Precentral", "Postcentral", "Frontal", "Parietal", "Temporal")
SUBJECTS = tuple(f"P{i:02}" for i in range(3, 13))
ENDS = np.arange(-3000, 2001, 50)  # ms, right edge of each 500 ms window
BASE = np.flatnonzero(np.isin(ENDS, [-2000, -1500]))
ZERO = int(np.flatnonzero(ENDS == 0)[0])
KEYS = ["day", "event", "td", "control_td"]


def log_power(x, curve=True):
    """Epochs start at −3.5 s. Return uncorrected β power per channel in dB."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 250, axis=-1)[..., ::25, :]
    if not curve:
        frames = np.take(frames, [*BASE, ZERO], axis=-2)
    taper = hann(250, sym=False).astype("f")
    y = (frames - frames.mean(-1, keepdims=True)) * taper
    # Zero padding to 500 samples gives 1 Hz bins. Include 13 through 29 Hz.
    psd = abs(rfft(y, n=500, axis=-1, workers=2)[..., 13:30]) ** 2
    psd *= 2 / (500 * (taper @ taper))
    return 10 * np.log10(np.maximum(psd.sum(-1), 1e-16))


def corrected(db):
    """Subtract mean log power at [−2.5,−2) and [−2,−1.5) s per trial and channel."""
    if db.shape[-1] not in (3, len(ENDS)):
        raise ValueError("Unexpected time axis")
    indices = [0, 1] if db.shape[-1] == 3 else BASE
    return db - np.take(db, indices, axis=-1).mean(-1, keepdims=True)


def clean(x):
    return (x.shape[0] == 2750 and np.isfinite(x).all()
            and (x.reshape(-1, 250, x.shape[-1]).std(axis=1) > 1e-6).all()
            and np.abs(x - np.median(x, axis=0)).max() < 2000)


def extract(r, pairs, channels, curve):
    """Keep complete, non-overlapping pairs in reach order, without rematching."""
    if (not pairs.h.eq(0).all() or not pairs.onset.is_monotonic_increasing
            or not np.allclose(pairs.td, pairs.onset, atol=1e-8, rtol=0)):
        raise ValueError("Expected chronological, zero-lead matches for one session")
    if not len(channels) or not set(channels) <= set(r.channels):
        raise ValueError("Missing usable electrodes")
    events = r.reaches.sort_values("start_time")
    start, stop = events.start_time.to_numpy(), events.stop_time.to_numpy()
    status, used, values = [], [], []
    for pair in pairs.itertuples():
        anchors = (pair.td, pair.control_td)
        if abs(anchors[0] - anchors[1]) < 5.5 or any(
                abs(t - u) < 5.5 for t in anchors for u in used):
            status.append("overlap")
            continue
        signals = []
        for t, expected in zip(anchors, ([pair.event], [])):
            if not r.usable(t - 3.5, t + 2):
                status.append("coverage")
                break
            hits = np.flatnonzero((start < t + 2) & (stop > t - 3.5))
            if hits.tolist() != expected:
                status.append("other_reach")
                break
            x = r.epoch(t, channels)
            if not clean(x):
                status.append("signal")
                break
            signals.append(x.T.astype("f"))
        else:
            status.append("ok")
            used.extend(anchors)
            values.append(log_power(np.stack(signals), curve))
    shape = (len(values), 2, len(channels), len(ENDS) if curve else 3)
    return np.asarray(status), np.asarray(values, dtype="f").reshape(shape)


def features(records, pairs, channels, subject):
    """Save pair identities and exclusions alongside the resulting log powers."""
    parts = [extract(records[day], group, channels, subject == "P01")
             for day, group in pairs.groupby("day", sort=False)]
    return {subject + "_keys": pairs[KEYS].to_numpy(),
            subject + "_channels": channels,
            subject + "_status": np.concatenate([s for s, _ in parts]),
            subject + "_db": np.concatenate([v for _, v in parts])}


def analyse(data, out):
    """Apply trial baselines and average electrodes within each ROI, then pairs."""
    grid = pd.read_csv(data / "channels.csv").sort_values("input_index").query("Grid60")
    other = pd.read_csv(data / "cross_channels.csv").query("Postcentral")
    p01 = pd.read_csv(data / "pairs_0.csv", float_precision="round_trip")
    cross = pd.read_csv(data / "cross_pairs.csv", float_precision="round_trip")
    audit, trials, curves = [], [], []
    with np.load(data / "beta.npz") as db:
        for subject in ("P01", *SUBJECTS):
            is_ref = subject == "P01"
            table = grid if is_ref else other[other.subject == subject]
            pairs = p01 if is_ref else cross[cross.subject == subject]
            np.testing.assert_array_equal(db[subject + "_channels"], table.channel)
            np.testing.assert_allclose(db[subject + "_keys"], pairs[KEYS], atol=1e-8, rtol=0)
            meta = pairs[KEYS].assign(subject=subject, status=db[subject + "_status"])
            audit.append(meta)
            keep = meta[meta.status == "ok"]
            v = corrected(db[subject + "_db"])
            if len(v) != len(keep) or not np.isfinite(v).all():
                raise ValueError(f"Inconsistent β data for {subject}")
            if is_ref:
                for region in REGIONS:
                    idx = np.flatnonzero(table.region.to_numpy() == region)
                    avg = v[:, :, idx].mean(2).mean(0, dtype=float)
                    curves.append(pd.DataFrame(dict(
                        region=region, channels=len(idx), pairs=len(v), end_ms=ENDS,
                        reach_db=avg[0], control_db=avg[1], diff_db=avg[0]-avg[1])))
            else:
                # Axes are pair, condition, channel, time. Last point ends at t=0.
                reach, control = v[..., -1].mean(2, dtype=float).T
                trials.append(keep.assign(reach_db=reach, control_db=control,
                                          diff_db=reach-control))
    pd.concat(audit).to_csv(out / "epoch_selection.csv", index=False)
    curve = pd.concat(curves, ignore_index=True)
    curve.to_csv(out / "P01_beta.csv", index=False)
    t = pd.concat(trials, ignore_index=True)
    t.to_csv(out / "cross_trials.csv", index=False)
    ind = t.groupby("subject")[["reach_db", "control_db", "diff_db"]].mean().reindex(SUBJECTS)
    ind.insert(0, "pairs", t.groupby("subject").size().reindex(SUBJECTS, fill_value=0))
    ind.to_csv(out / "cross_subjects.csv")
    # Equal participant weighting. Subjects without usable pairs have no direction.
    d = ind.loc[ind.pairs > 0, "diff_db"].to_numpy()
    n = len(d)
    if not n:
        raise ValueError("No eligible participants")
    weights = np.random.default_rng(122162).multinomial(n, np.full(n, 1/n), size=20000)
    low, high = np.quantile(weights @ d / n, [.025, .975])
    group = dict(participants=n, lower=int((d < 0).sum()), pairs=int(ind.pairs.sum()),
                 mean_db=d.mean(), low_db=low, high_db=high)
    pd.DataFrame([group]).to_csv(out / "cross_group.csv", index=False)
    return curve, group
