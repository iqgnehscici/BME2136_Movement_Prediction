"""Run both slides from the included features or rebuild them from AJILE12."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

import beta
from classification import build_features, classify
from recordings import recording

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def rebuild(folder, data, project=None, atlas=None):
    """Regenerate experiment inputs under the output directory. Originals are read-only."""
    from anatomy import p01_channels, cross_channels
    from matching import match_p01_both, match_day

    data.mkdir(exist_ok=True, parents=True)
    print("P01  Matching wrist trajectories on days 3 and 4", flush=True)
    with ExitStack() as stack:
        records = {d: stack.enter_context(recording(folder, "P01", d)) for d in (3, 4)}
        if atlas is None:
            channels = pd.read_csv(DATA / "channels.csv")
            np.testing.assert_array_equal(channels.channel,
                                          np.intersect1d(records[3].channels, records[4].channels))
        else:
            channels = p01_channels(records, atlas)
        channels.to_csv(data / "channels.csv", index=False)
        pairs = match_p01_both(records)
        grid = channels.loc[channels.Grid60, "channel"].to_numpy()
        print("P01  Extracting log power for the five grid regions", flush=True)
        values = beta.features(records, pairs[0], grid, "P01")

    for h, m in pairs.items():
        print(f"P01  {h} ms lead, {len(m)} pairs, extracting classification features", flush=True)
        m.to_csv(data / f"pairs_{h}.csv", index=False)
        build_features(m, folder, channels, data / f"classification_{h}.npz")

    tables, paired = [], []
    if atlas is None:
        saved = pd.read_csv(DATA / "cross_channels.csv")
    for s in beta.SUBJECTS:
        print(f"{s}  Day 3 wrist matching and postcentral power", flush=True)
        with recording(folder, s, 3, project) as r:
            if atlas is None:
                table = saved.loc[saved.subject == s]
                np.testing.assert_array_equal(table.channel, r.channels)
            else:
                table = cross_channels(r, s, atlas)
            tables.append(table)
            m = match_day(r)
            m.insert(0, "subject", s)
            paired.append(m)
            cols = table.loc[table.Postcentral, "channel"].to_numpy()
            values.update(beta.features({3: r}, m, cols, s))
    pd.concat(tables).to_csv(data / "cross_channels.csv", index=False)
    pd.concat(paired).to_csv(data / "cross_pairs.csv", index=False)
    np.savez_compressed(data / "beta.npz", **values)


def report(data, out, mesh=None):
    from figures import bars, time_courses
    from grid import draw_grid

    scores = []
    for h in (100, 0):
        pairs = pd.read_csv(data / f"pairs_{h}.csv", float_precision="round_trip")
        result = classify(data / f"classification_{h}.npz", pairs)
        result.insert(1, "Start (ms)", -500 - h)
        result.insert(2, "End (ms)", -h)
        scores.append(result)
        bars(result, out)
    summary = pd.concat(scores, ignore_index=True)
    summary.to_csv(out / "P01_AUROC.csv", index=False, float_format="%.9f")
    print(summary[["Start (ms)", "End (ms)", "Input", "Pairs", "Low-motion controls",
                   "Wrist-matched controls"]].round(4).to_string(index=False))
    draw_grid(pd.read_csv(data / "channels.csv"), mesh, out)
    curves, group = beta.analyse(data, out)
    time_courses(curves, group, out)
    print(curves.query("end_ms == 0").round(4).to_string(index=False))
    print(f"Postcentral, lower before reach: {group['lower']}/{group['participants']}, "
          f"mean difference {group['mean_db']:.3f} dB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    raw = parser.add_mutually_exclusive_group()
    raw.add_argument("--project", type=Path, help="Original local project with ajile12/ and offline caches")
    raw.add_argument("--nwb-dir", type=Path, help="AJILE12 directory containing all required NWB files")
    parser.add_argument("--atlas-dir", type=Path, help="Reassign contacts using ROI_MNI_V4.nii and .txt")
    parser.add_argument("--mesh", type=Path, help="Re-render the left surface from the FieldTrip MAT file")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.atlas_dir and not (args.nwb_dir or args.project):
        parser.error("--atlas-dir requires --project or --nwb-dir")
    if not (DATA / "beta.npz").is_file() and not (args.project or args.nwb_dir):
        parser.error("Source-only package. Supply --project or --nwb-dir, --atlas-dir and --mesh. See README.md.")
    if not args.atlas_dir and not (DATA / "channels.csv").is_file():
        parser.error("No cached channel table. Supply --atlas-dir.")
    if not args.mesh and not (DATA / "left_surface.npz").is_file():
        parser.error("No cached surface. Supply --mesh.")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    data = DATA
    if args.project or args.nwb_dir:
        data = out / "rebuilt"
        folder = args.project / "ajile12" if args.project else args.nwb_dir
        rebuild(folder, data, args.project, args.atlas_dir)
    report(data, out, args.mesh)
    print(f"Outputs: {out}")


if __name__ == "__main__":
    main()
