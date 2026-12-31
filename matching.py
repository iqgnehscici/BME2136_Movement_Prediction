"""Select low-motion controls, then rematch the same reaches on both wrist tracks.

Times are seconds from the start of a recording day. td is the EXCLUDED end
of a 500 ms window. h is the lead time in ms, not the length of the window.
Only P01 uses ECoG for the original missing/flat-signal eligibility check.
The subsequent matching objective uses wrist data and behavioral labels only.
"""
import numpy as np
import pandas as pd

# Each wrist contributes 15 descriptors. The first nine use multiplicative
# calipers with near-zero offsets. Other columns are position and displacement.
OFFSET = np.array([5, 2, 5, 2, 8, 6, 12, 12, 8])
LOG_LIMIT = np.log([1.45, 1.8, 1.5, 1.65, 2., 2., 1.8, 1.7, 2.1])
WEIGHT = [1.7, 1.3, 1.1, 1.1, .9, .35, .35, .5, .5, .55, .55, .4, .4, .35, .35]


def _frame(t):
    return np.ceil(t * 30 - 1e-7).astype(int)


def _valid(x):
    return (np.isfinite(x).all((1, 2)) & (x > 0).all((1, 2))
            & (np.ptp(x, axis=1).max(1) >= .05))


def _motion(x):
    speed = 30 * np.linalg.norm(np.diff(x, axis=1), axis=2)
    radius = np.linalg.norm(x - np.median(x, axis=1, keepdims=True), axis=2).max(1)
    p95 = np.quantile(speed, .95, axis=1)
    return speed, radius, p95, (radius <= 5) & (p95 <= 40)


def _describe(tracks, end):
    """Describe 15 frames per wrist, excluding the decision frame."""
    valid = np.ones(len(end), bool)
    quiet = np.zeros(len(end), int)
    values = []
    for side, track in enumerate(tracks):
        x = track[end[:, None] + np.arange(-15, 0)]
        v, span, p95, still = _motion(x)
        valid &= _valid(x) & (v.max(1) <= 1200)  # reject jumps >40 px/frame
        quiet += still.astype(int) * (1 << side)
        d = x[:, -1] - x[:, 0]
        values.append(np.c_[v.mean(1), np.linalg.norm(d, axis=1), np.sqrt((v*v).mean(1)),
                            span, v[:, -3:].mean(1), v.std(1), v.max(1), p95, v[:, :3].mean(1),
                            x.mean(1), d, x[:, -1] - x[:, -4]])
    return np.hstack(values), valid, quiet


def _scale(z):
    x = z.reshape(-1, 2, 15).copy()
    x[:, :, :9] = np.log(OFFSET + x[:, :, :9]) / LOG_LIMIT
    x[:, :, 9:11] /= 55
    x[:, :, 11:13] = np.arcsinh(x[:, :, 11:13] / 4) / 1.5
    x[:, :, 13:] = np.arcsinh(x[:, :, 13:] / 1.5) / 1.5
    return x


class _Day:
    """Index awake, labeled epochs at 10 ms and pose at 30 Hz."""

    def __init__(self, r):
        if r.fs != 500 or r.t0 != 0:
            raise ValueError("Expected 500 Hz ECoG starting at zero")
        self.tracks = []
        for side in ("L", "R"):
            seq = r.f[f"processing/behavior/Position/{side}_Wrist"]
            if seq["starting_time"][()] != 0 or seq["starting_time"].attrs["rate"] != 30:
                raise ValueError("Expected 30 Hz wrist tracks starting at zero")
            self.tracks.append(seq["data"][:].astype(float))
        events = r.reaches.sort_values("start_time")
        self.on = events.start_time.to_numpy(float)
        self.stop = np.maximum.accumulate(events.stop_time.to_numpy(float))
        self.duration = min(r.duration, min(map(len, self.tracks)) / 30)
        self.state = np.full(int(self.duration * 100), -1, np.int16)
        blocked = np.zeros(len(self.state), bool)
        for code, row in zip(pd.factorize(r.epochs.labels)[0], r.epochs.itertuples()):
            lo, hi = row.start_time * 100, row.stop_time * 100
            if not row.labels or "Sleep/rest" in row.labels or "Blocklist" in row.labels:
                blocked[int(lo):int(np.ceil(hi))] = True
            else:
                self.state[int(np.ceil(lo)):int(hi)] = code
        self.state[blocked] = -1
        self.bad = np.r_[0, np.cumsum(self.state < 0)]

    def usable(self, a, b):
        return self.bad[np.ceil(b * 100).astype(int)] == self.bad[np.floor(a * 100).astype(int)]

    def neighbors(self, t):
        k = np.searchsorted(self.on, t, side="right")
        return np.r_[-np.inf, self.stop][k], np.r_[self.on, np.inf][k]

    def initial(self, day):
        """Use an 8 Hz grid for the original quiet comparison and eligibility."""
        grid = np.arange(24, int((self.duration - 3) * 8)) / 8
        grid = grid[np.isin(grid // 3600, np.unique(self.on // 3600))]
        prev, nxt = self.neighbors(grid)
        quiet = grid[self.usable(grid - 2, grid + 1.5) & (prev <= grid - 2) & (nxt >= grid + 3.001)]
        # For initial controls, BOTH wrists must be quiet over a full second.
        keep = []
        for part in np.array_split(quiet, 1 + len(quiet) // 5000):
            ok = np.ones(len(part), bool)
            for track in self.tracks:
                x = track[_frame(part - .5)[:, None] + np.arange(30)]
                ok &= _valid(x) & _motion(x)[-1]
            keep.append(part[ok])
        quiet = np.concatenate(keep)
        states = self.state[(quiet * 100).astype(int)]
        ticks = grid[self.usable(grid - .5, grid + .5) & (prev <= grid - .5) & (nxt <= grid + .5)]
        for track in self.tracks:
            ticks = ticks[_valid(track[_frame(ticks)[:, None] + np.arange(-15, 0)])]
        ids = np.searchsorted(self.on, ticks, "right")
        taken = np.zeros(len(quiet), bool)
        rng = np.random.default_rng(4030 + day)
        rows = []
        for i, t in enumerate(self.on):
            if (t < 2 or t + .5 > self.duration or not self.usable(t - 2, t + .5)
                    or (i and self.stop[i - 1] > t - 2) or i not in ids):
                continue
            history = _frame(t) + np.arange(-60, 0)
            if not all(_valid(x[history][None])[0] for x in self.tracks):
                continue
            pool = np.flatnonzero((quiet // 3600 == t // 3600)
                                  & (states == self.state[int(t * 100)]) & ~taken)
            if len(pool):
                old = quiet[pool[np.argmin(abs(quiet[pool] - t))]]
                taken |= abs(quiet - old) < 1
                rows.append((day, i, t, old, rng.choice(ticks[ids == i])))
        return pd.DataFrame(rows, columns=["day", "event", "onset", "old_td", "tick"])

    def pool(self, hour):
        """Rescan all eligible frames in the same hour, not just quiet controls."""
        j = np.arange(max(hour * 108000, 100),
                      min((hour + 1) * 108000, len(self.state) * .30 - 120), dtype=int)
        t = j / 30
        prev, nxt = self.neighbors(t)
        j = j[(prev <= t - 2.04) & (nxt >= t + 3.001) & self.usable(t - 2.04, t + 1.5)]
        parts = [_describe(self.tracks, a) for a in np.array_split(j, 1 + len(j) // 12000)]
        z, ok, quiet = [np.concatenate(a) for a in zip(*parts)]
        return j[ok] / 30, z[ok], quiet[ok]


def _p01_quality(r, rows, channels):
    """Keep the original P01 cohort. These extra windows only check coverage
    and flat signals for the shared cohort. None enters the prediction model.
    """
    ds = r.e["data"]
    scale = float(ds.attrs.get("conversion", 1)) * 1e6
    if "channel_conversion" in r.e:
        scale *= r.e["channel_conversion"][:][channels]
    onset = rows.onset.to_numpy()
    windows = np.c_[onset[:, None] + [-.1, -.25, -.5, -1., -1.5, .5], rows.tick, rows.old_td]
    ends = np.ceil(windows * 500 - 1e-6).astype(int)
    ok = np.ones(len(rows), bool)
    for stop, i in sorted((stop, i) for i, times in enumerate(ends) for stop in times):
        x = ds[stop - 250:stop, :][:, channels].astype(float) * scale
        ok[i] &= np.isfinite(x).all() and x.std(0).min() > 1e-6
    return rows.loc[ok]


def _shortlist(row, day, pool, scaled, cuts, target, quiet):
    """Match behavioral state, time block, stillness per wrist, then motion."""
    frames, z, code = pool
    # Preserve the offset of the decision relative to the 30-Hz frame grid.
    t = frames - (_frame(row.td) / 30 - row.td)
    same = ((code == quiet) & (day.state[(t * 100).astype(int)] == day.state[int(row.td * 100)])
            & (t // 3600 == row.hour % 24)
            & (np.searchsorted(cuts, row.day * 86400 + t - .5 + row.h / 1000) == row.fold))
    ids = np.flatnonzero(same)
    goal = _scale(target)[0]
    for side in (0, 1):
        ids = ids[np.abs(scaled[ids, side, 0] - goal[side, 0]) <= 1]
    delta = scaled[ids] - goal
    ok = ((np.abs(delta[:, :, :9]).max((1, 2)) <= 1)
          & (np.linalg.norm(delta[:, :, 9:11], axis=2).max(1) <= 1.5))
    ids = ids[ok]
    if not len(ids):
        return None
    cost = ((delta[ok] ** 2) * WEIGHT).sum((1, 2))
    order = np.argsort(cost)[:100]
    return t[ids[order]], z[ids[order]], cost[order], len(ids)


def _assign(df, target, options):
    """Choose scarce matches first. Improve group balance within each fold."""
    chosen = {}
    for _, group in df.groupby(["hour", "fold"]):
        taken = []
        ids = sorted((i for i in group.index if i in options), key=lambda i: options[i][3])
        for i in ids:
            t = options[i][0]
            ok = (abs(t[:, None] - taken) >= 1).all(1)
            if ok.any():
                chosen[i] = np.flatnonzero(ok)[0]
                taken.append(t[chosen[i]])

    def features(z):
        return np.c_[z, _scale(z).reshape(z.shape)]

    for _, group in df.loc[df.index.isin(chosen)].groupby("fold"):
        ids = list(group.index)
        mu = features(target[ids])
        denom = mu.std(axis=0) * len(ids) + 1e-9
        diffs = {i: (features(options[i][1]) - mu[k]) / denom for k, i in enumerate(ids)}
        total = sum(diffs[i][chosen[i]] for i in ids)
        for _ in range(4):
            for i in ids:
                t, _, cost, _ = options[i]
                total -= diffs[i][chosen[i]]
                used = [options[j][0][chosen[j]] + (df.at[j, "day"] - df.at[i, "day"]) * 86400
                        for j in ids if j != i]
                ok = (abs(t[:, None] - used) >= 1).all(1) & (cost <= cost.min() + 1.6)
                if ok.any():
                    penalty = np.square(np.maximum(abs(total + diffs[i]) - .04, 0)).sum(axis=1)
                    chosen[i] = np.argmin(np.where(ok, cost + 40 * penalty, np.inf))
                total += diffs[i][chosen[i]]

    # Also enforce the one-second exclusion across hour/fold boundaries.
    kept = {}
    for i, j in chosen.items():
        t = options[i][0][j]
        if all(abs(t - u) >= .999999 or df.at[i, "day"] != df.at[k, "day"]
               for k, u in kept.items()):
            kept[i] = t
    out = df.loc[sorted(kept)].copy()
    out["control_td"] = [kept[i] for i in out.index]
    columns = ["day", "event", "onset", "fold", "td", "old_td", "control_td", "h", "hour"]
    return out[[key for key in columns if key in out]].reset_index(drop=True)


def _match(records, leads, p01):
    days = {d: _Day(r) for d, r in sorted(records.items())}
    initial = []
    for d, day in days.items():
        rows = day.initial(d)
        if p01:
            rows = _p01_quality(records[d], rows, np.intersect1d(records[3].channels, records[4].channels))
        initial.append(rows)
    df = pd.concat(initial, ignore_index=True).drop(columns="tick")
    if not p01:
        df = df.drop(columns="old_td")
    # Five contiguous blocks. Reproduce the original cut convention for each cohort.
    clock = df.day * 86400 + df.onset - (0 if p01 else .5)
    blocks = np.array_split(clock.to_numpy(), min(5, max(1, len(df))))
    cuts = np.array([b[-1] for b in blocks[:-1]])
    df["fold"] = np.searchsorted(cuts, clock)
    df["hour"] = (df.day * 24 + df.onset // 3600).astype(int)
    positive = {h: df.assign(h=h, td=df.onset - h / 1000) for h in leads}
    target = {h: np.empty((len(df), 30)) for h in leads}
    options = {h: {} for h in leads}
    for hour, group in df.groupby("hour"):
        day = days[hour // 24]
        pool = day.pool(hour % 24)
        scaled = _scale(pool[1])
        for h in leads:
            a = positive[h].loc[group.index]
            z, valid, quiet = _describe(day.tracks, _frame(a.td.to_numpy()))
            target[h][a.index] = z
            for k, row in enumerate(a.itertuples()):
                if valid[k] and row.td // 3600 == row.hour % 24:
                    shortlist = _shortlist(row, day, pool, scaled, cuts, z[k], quiet[k])
                    if shortlist is not None:
                        options[h][row.Index] = shortlist
    return {h: _assign(positive[h], target[h], options[h]) for h in leads}


def match_p01(records, lead_ms):
    """Match P01 from open NWB readers keyed by recording day (3 and 4)."""
    if lead_ms not in (0, 100):
        raise ValueError("Use 0 or 100 ms for the presentation analyses")
    return _match(records, (lead_ms,), True)[lead_ms]


def match_p01_both(records):
    """Generate both P01 windows in a single pass over the recordings."""
    return _match(records, (0, 100), True)


def match_day(r):
    """Match day 3 of one additional participant, at onset (no lead)."""
    return _match({3: r}, (0,), False)[0]
