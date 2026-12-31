"""Presentation figures. Panels read the same computed values as the CSV tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, FuncFormatter
import numpy as np

FONT = {"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "path",
        "svg.hashsalt": "BME-2136"}
INK, MID = "#192D40", "#415769"
REGIONS = {
    "Precentral": ("Precentral", "#C34C11", "-"),
    "Postcentral": ("Postcentral", "#006F78", "-"),
    "Frontal": ("Other frontal", "#386FA7", (0, (4, 2.3))),
    "Parietal": ("Other parietal", "#8757A1", "-"),
    "Temporal": ("Temporal", "#566878", (0, (1, 2.2))),
}


def _save(fig, out, stem):
    for ext in ("png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=300, facecolor="white",
                    metadata={"Creator": "BME 2136"})
    plt.close(fig)


@plt.rc_context(FONT)
def bars(scores, out):
    """For each input, hold reaches fixed and compare the two control choices."""
    h = int(scores["Lead time (ms)"].iloc[0])
    n = int(scores["Pairs"].iloc[0])
    inputs = {"Wrist motion": "Wrist motion", "All85": "All ECoG (85)",
              "Precentral6": "Precentral (6)", "Postcentral5": "Postcentral (5)"}
    data = scores.set_index("Input").loc[list(inputs)]
    title = (f"Prediction AUROC at {h} ms before reach onset" if h
             else "Classification AUROC (−500 to 0 ms relative to reach onset)")
    fig, ax = plt.subplots(figsize=(11.6, 6.45), dpi=100)
    fig.subplots_adjust(left=.093, right=.99, top=.795, bottom=.162)
    fig.text(.015, .97, title, fontsize=20, color=INK, weight="bold", ha="left", va="top")
    x, width = np.arange(len(data)), 1/2.65
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DCE4EA", lw=1)
    ax.set(xlim=(-.5, len(x)-.5), ylim=(0, 1), yticks=np.arange(0, 1.01, .2))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xticks(x, list(inputs.values()))
    ax.tick_params(axis="both", labelsize=15, pad=8, length=0, colors="#475C6B")
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#D4D4D4")
        ax.spines[side].set_linewidth(.85)
    ax.spines[["right", "top"]].set_visible(False)
    handles = []
    for j, (col, label, color) in enumerate([
        ("Low-motion controls", "Before matching", "#245982"),
        ("Wrist-matched controls", "After matching", "#A6000A")
    ]):
        rects = ax.bar(x + (j-.5)*width, data[col], width=width, color=color, edgecolor="none", zorder=2)
        ax.bar_label(rects, fmt="%.3f", padding=5, fontsize=14, color="#111820",
                     bbox=dict(facecolor="white", edgecolor="none", pad=.4))
        handles.append(Line2D([], [], marker="s", color=color, label=label, ms=10, markeredgewidth=0, lw=0))
    handles.append(ax.axhline(.5, color="#8499AB", lw=1.55, linestyle=(0, (4, 3)),
                              zorder=3, label="Chance (0.50)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(.525, .906),
               handlelength=1.4, handletextpad=.32, columnspacing=1.3, frameon=False,
               labelcolor="#475C6B", fontsize=16)
    features = "include β and high γ power" if h else "use β and high γ log RMS"
    fig.text(.016, .026, f"P01, {n} pairs. Logistic regression with five temporal folds. ECoG features {features}.",
             ha="left", va="bottom", fontsize=13.5, color=INK)
    _save(fig, out, f"P01_{h}ms_bar" if h else "P01_onset_bar")


def _panel(ax, df, regions, column):
    ax.grid(axis="y", color="#DBE3E9", lw=1.)
    ax.set_axisbelow(True)
    ax.spines[["left", "bottom"]].set_color("#B8C6D1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xlim=(-1500, 1500), ylim=(-3.1, 1.15), yticks=[-3, -2, -1, 0, 1],
           xticks=np.arange(-1500, 1501, 500))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:g}".replace("-", "−")))
    ax.tick_params(axis="both", colors=MID, labelsize=13.6, length=0, pad=6)
    ax.axhline(0, color="#99AABC", lw=1.1)
    ax.axvline(0, ls=(0, (4, 3)), lw=1.55, color="#8194A6")
    for region in regions:
        label, color, style = REGIONS[region]
        part = df.loc[df.region == region]
        ax.plot(part.end_ms, part[column], color=color, ls=style,
                lw=2.45 if region == "Temporal" else 2.85,
                label=f"{label} ({part.channels.iloc[0]})",
                solid_capstyle="round", dash_capstyle="round")
        if region == "Postcentral":
            val = part.loc[part.end_ms == 0, column].item()
            ax.scatter(0, val, s=79, edgecolor="white", lw=1.25, color=color, zorder=9)
            ax.annotate(f"{val:+.3f} dB".replace("-", "−"), xy=(0, val), xytext=(-205, -1.75),
                        color=color, fontsize=14.2, fontweight="bold", ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", color=color, lw=1.4, shrinkA=4, shrinkB=5,
                                        connectionstyle="angle,angleA=0,angleB=62,rad=0"))


@plt.rc_context(FONT)
def time_courses(curves, group, out):
    """Top panels show the two central gyri. Bottom panels cover the other grid electrodes."""
    df = curves.loc[curves.end_ms.abs() <= 1500]
    fig, axes = plt.subplots(2, 2, figsize=(14, 6.42), sharex=True, sharey=True)
    fig.subplots_adjust(left=.064, right=.762, top=.903, bottom=.240, wspace=.095, hspace=.115)
    areas = [("Precentral", "Postcentral"), ("Frontal", "Parietal", "Temporal")]
    for row, regions in enumerate(areas):
        for k, column in enumerate(("reach_db", "control_db")):
            _panel(axes[row, k], df, regions, column)
        handles, names = axes[row, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="center left", bbox_to_anchor=(.779, [.748, .396][row]),
                   frameon=False, borderaxespad=0, borderpad=.05, handlelength=1.53,
                   handletextpad=.39, labelcolor=MID, labelspacing=.68,
                   prop={"size": 16.1, "weight": "bold"})
    for ax, title in zip(axes[0], ("Reach trials", "Wrist-matched controls")):
        ax.set_title(title, color=INK, fontsize=17.8, fontweight="bold", loc="left", pad=8)
    fig.text(.007, .57, "β power change from baseline (dB)", ha="left", va="center",
             rotation=90, fontsize=15.5, color=INK)
    fig.text(.415, .136, "End of 500 ms window relative to onset or control reference (s)",
             ha="center", color=INK, fontsize=14.4)
    fig.text(.782, .172, f"P01, {df.pairs.iloc[0]} matched pairs", fontsize=13.8, color=MID)
    fig.text(.782, .128, "Baseline from −2.5 to −1.5 s", fontsize=13.3, color=MID)
    fig.add_artist(Line2D([.014, .983], [.103, .103], color="#CCD7DF", lw=1.1, transform=fig.transFigure))
    msg = (f"In the final 500 ms, {group['lower']} of {group['participants']} other participants "
           "had lower postcentral β power before a reach than in matched controls.")
    fig.text(.5, .035, msg, color=REGIONS["Postcentral"][1], ha="center", fontsize=16.4, fontweight="bold")
    _save(fig, out, "P01_regions_aligned")
