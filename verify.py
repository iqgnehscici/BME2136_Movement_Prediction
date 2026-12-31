"""Regression checks. These reference numbers are never imported by the analysis."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from beta import log_power, corrected, ZERO


def check_windows():
    # Future changes must not affect any pre-onset β value or the zero endpoint.
    x = np.random.default_rng(13).normal(size=(2, 5, 2750)).astype("f")
    curve = corrected(log_power(x))
    x[..., 1750:] += 100000
    np.testing.assert_array_equal(curve[..., :ZERO+1], corrected(log_power(x))[..., :ZERO+1])
    np.testing.assert_allclose(curve[..., ZERO], corrected(log_power(x, False))[..., -1],
                               rtol=0, atol=1e-5)


def check(out):
    check_windows()
    scores = pd.read_csv(out / "P01_AUROC.csv")
    labels = ["Wrist motion", "All85", "Precentral6", "Postcentral5"]
    for h, n, expected in [
        (100, 238, [[.809441424, .517936586], [.669214745, .603841537],
                    [.599922322, .553597910], [.683620507, .609402585]]),
        (0, 245, [[.824106622, .532528113], [.708354852, .639933361],
                  [.636684715, .559433569], [.700791337, .609995835]])
    ]:
        part = scores[scores["Lead time (ms)"] == h].set_index("Input").loc[labels]
        np.testing.assert_array_equal(part["Pairs"], n)
        np.testing.assert_array_equal(part["Start (ms)"], -500-h)
        np.testing.assert_array_equal(part["End (ms)"], -h)
        np.testing.assert_allclose(part[["Low-motion controls", "Wrist-matched controls"]],
                                   expected, rtol=0, atol=1e-7)
    curve = pd.read_csv(out / "P01_beta.csv")
    at_zero = curve[curve.end_ms == 0].set_index("region")
    np.testing.assert_array_equal(at_zero.pairs, 189)
    np.testing.assert_allclose(at_zero.loc["Postcentral", ["reach_db", "control_db"]],
                               [-.63437762, .03361230], rtol=0, atol=2e-5)
    audit = pd.read_csv(out / "epoch_selection.csv")
    n = audit.groupby("subject").size()
    np.testing.assert_array_equal([n.P01, n.drop("P01").sum()], [245, 355])
    ind = pd.read_csv(out / "cross_subjects.csv").set_index("subject")
    np.testing.assert_array_equal(ind.pairs, [136, 5, 22, 54, 17, 17, 7, 21, 6, 0])
    np.testing.assert_array_equal(ind.index[ind.diff_db > 0], ["P04"])
    stats = pd.read_csv(out / "cross_group.csv").iloc[0]
    np.testing.assert_array_equal(stats[["participants", "lower", "pairs"]], [9, 8, 285])
    np.testing.assert_allclose(stats[["mean_db", "low_db", "high_db"]],
                               [-1.0264819, -1.7143568, -.3843722], rtol=0, atol=2e-5)
    for name in ("P01_100ms_bar", "P01_onset_bar", "P01_grid", "P01_regions_aligned"):
        for ext in ("png", "svg"):
            file = out / f"{name}.{ext}"
            if not file.is_file() or file.stat().st_size == 0:
                raise FileNotFoundError(file)
    print("PASS: both windows, 16 AUROCs, beta timing, P01, 8/9 participants and four figures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    check(parser.parse_args().out)
