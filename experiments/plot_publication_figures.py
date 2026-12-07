"""Redraw the six paper figures from saved measurements, without rerunning DSP."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/eeg-spmb-matplotlib")
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator
import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "revision"
COLUMN = 3.14
FULL = 6.5
LABELS = {"chbmit": "CHB-MIT", "sleepedf": "Sleep-EDF", "hmc": "HMC",
          "cap": "CAP", "bdsp": "BDSP"}
COLORS = ["#176788", "#bb6630", "#39845e", "#805e9b", "#a34860"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 9,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "lines.linewidth": 1.2})


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    # Fixed physical size: LaTeX includes these at 1:1 scale. PNGs serve the poster.
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def context():
    rows = read("context_sweep.csv")
    req = read("context_requirements.csv")
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.8), layout="constrained")
    for color, fs in zip(COLORS, [100, 200, 256, 512]):
        sub = [r for r in rows if int(r["fs"]) == fs and int(r["taps"]) == 202
               and r["valid_call"] == "True"]
        cs = sorted({float(r["context_s"]) for r in sub})
        err = [max(float(r["rmse_uv"]) for r in sub if float(r["context_s"]) == c)
               for c in cs]
        # Exact zero values cannot be located on a log axis; do not invent a floor.
        axes[0].plot(cs, np.ma.masked_less_equal(err, 0), "o-", ms=2.5,
                     color=color, label=f"{fs} Hz")
    axes[0].axhline(.1, color="black", ls=":", lw=.8)
    axes[0].set(xlabel="Context per side (s)", ylabel="Worst RMSE (µV)", yscale="log")
    axes[0].yaxis.set_major_locator(LogLocator(numticks=4))
    axes[0].legend(ncol=2, loc="upper right", handlelength=1.1,
                   columnspacing=.8, borderpad=.25)
    for color, taps in zip(COLORS, [52, 202, 402]):
        sub = sorted([r for r in req if int(r["taps"]) == taps], key=lambda r: int(r["fs"]))
        x = [int(r["fs"]) for r in sub]
        axes[1].plot(x, [float(r["call_min_context_s"]) for r in sub], "--", color=color)
        axes[1].plot(x, [float(r["smallest_tested_fidelity_context_s"]) for r in sub],
                     "o-", ms=3, color=color, label=f"{taps} coeff.")
    axes[1].set(xlabel="Sampling rate (Hz)", ylabel="Context per side (s)", xticks=[100, 256, 512])
    axes[1].legend(ncol=3, handlelength=.9, columnspacing=.6, loc="upper right", borderpad=.25)
    axes[1].yaxis.set_major_locator(MaxNLocator(3))
    save(fig, "fig_context_requirements")


def pairs():
    rows = read("real_fidelity.csv")
    fig, axes = plt.subplots(1, 5, figsize=(FULL, 1.7), sharey=True, layout="constrained")
    for ax, (ds, label) in zip(axes, LABELS.items()):
        by_record = defaultdict(list)
        for r in rows:
            if r["dataset"] == ds and float(r["context_s"]) == 2:
                by_record[(r["subject"], r["recording"])].append(
                    [float(r["naive_rmse_uv"]), float(r["context_rmse_uv"])])
        by_subject = defaultdict(list)
        for (subject, _), v in by_record.items():
            by_subject[subject].append(np.mean(v, axis=0))
        for v in by_subject.values():
            ax.plot([0, 1], np.mean(v, axis=0), "o-", ms=2.5, alpha=.65, color=COLORS[0])
        ax.set(title=label, xticks=[0, 1], xticklabels=["Alone", "+2 s"], yscale="log", xlim=(-.2, 1.2))
        ax.yaxis.set_major_locator(LogLocator(numticks=4))
    axes[0].set_ylabel("Subject seam RMSE (µV)")
    save(fig, "fig_subject_pairs")


def edges():
    rows = read("edge_error_profiles.csv")
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.8), sharey=True, layout="constrained")
    for ax, loc, label in zip(axes, ["record_start", "record_end"], ["Record start", "Record end"]):
        for color, policy in zip(COLORS, ["even_reflection", "real_one_sided_context"]):
            sub = [r for r in rows if r["dataset"] == "chbmit" and r["location"] == loc and r["policy"] == policy]
            xs = sorted({float(r["distance_s"]) for r in sub})
            ys = [max(1e-10, np.median([float(r["rmse_uv"]) for r in sub if float(r["distance_s"]) == x])) for x in xs]
            ax.plot(xs, ys, "o-", ms=2.2, color=color)
        ax.set(title=label, xlabel="Distance (s)", yscale="log", xticks=[0, 2, 4])
        ax.yaxis.set_major_locator(LogLocator(numticks=4))
    axes[0].set_ylabel("Median RMSE (µV)")
    fig.legend([Line2D([], [], color=c) for c in COLORS[:2]],
               ["Even reflection", "Real context"], loc="outside upper center", ncol=2,
               frameon=False, handlelength=1.2, columnspacing=.8)
    save(fig, "fig_record_edge_decay")


def spectral():
    rows = read("spectral_summary.csv")
    fig, ax = plt.subplots(figsize=(COLUMN, 1.85), layout="constrained")
    cases = ["interior_tones", "theta_boundary_7.9Hz", "alpha_boundary_8.1Hz"]
    estimators = ["welch", "welch_pre_hann", "multitaper", "multitaper_pre_hann"]
    labels = ["Welch", "Welch + Hann", "Multitaper", "MT + Hann"]
    for i, (est, label, color) in enumerate(zip(estimators, labels, COLORS)):
        ys = [float(next(r["mean_abs_bias_pp"] for r in rows if r["case"] == case and r["estimator"] == est)) for case in cases]
        ax.bar(np.arange(3) + (i - 1.5) * .18, ys, width=.18, color=color, label=label)
    ax.set(xticks=[0, 1, 2], xticklabels=["Interior", "7.9 Hz", "8.1 Hz"],
           ylabel="Mean absolute bias (pp)", ylim=(0, 6.6))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=2,
               frameon=False, columnspacing=.8, handlelength=1.2)
    save(fig, "fig_spectral_truth")


def runtime():
    rows = read("runtime_requests.csv")
    scaling = read("runtime_scaling.csv")
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.8), layout="constrained")
    for color, (ds, label) in zip(COLORS, LABELS.items()):
        v = np.sort([float(r["total_dsp_ms"]) for r in rows if r["dataset"] == ds])
        axes[0].plot(v, np.arange(1, len(v) + 1) / len(v), label=label, color=color)
    axes[0].set(xlabel="Filter + feature request (ms)", ylabel="Cumulative fraction", xlim=(0, 8), yticks=[0, .5, 1])
    axes[0].legend(ncol=2, loc="lower right", columnspacing=.7, handlelength=1, borderpad=.25)
    for color, taps in zip(COLORS, [52, 102, 202, 402]):
        sub = sorted([r for r in scaling if int(r["taps"]) == taps], key=lambda r: int(r["channels"]))
        axes[1].plot([int(r["channels"]) for r in sub], [float(r["median_ms"]) for r in sub],
                     "o-", ms=3, color=color, label=f"{taps} coeff.")
    axes[1].set(xlabel="Independent channels", ylabel="Median filter time (ms)", xticks=[1, 4, 8, 16])
    axes[1].legend(ncol=2, loc="upper left", columnspacing=.7, handlelength=1, borderpad=.25)
    save(fig, "fig_runtime_distribution")


def schematic():
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 2.1), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1.5]})
    ax = axes[0]
    ax.plot([0, 10], [1, 1], color="#243541", lw=2)
    for x in [0, 10]:
        ax.plot([x, x], [.75, 1.25], color="#243541")
    for a, b in [(2, 3), (7, 8)]:
        ax.axvspan(a, b, ymin=.25, ymax=.65, color="#e9cfa9")
    ax.axvspan(3, 7, ymin=.25, ymax=.65, color="#bbdbe0")
    ax.text(0, 1.55, "Record start", ha="left")
    ax.text(10, 1.55, "Record end", ha="right")
    ax.text(5, .95, "Viewport", ha="center", va="center")
    ax.text(5, .2, "Fetch real context on both sides", ha="center")
    ax.set(xlim=(-.1, 10.1), ylim=(0, 2))
    ax.axis("off")
    ax = axes[1]
    labels = ["EDF read", "Filter / crop", "Features", "JSON / HTTP", "Decode / draw", "2 frame\ncallbacks"]
    for i, label in enumerate(labels):
        col, row = i % 3, i // 3
        x, y = col * 3.4, 2.15 - row * 1.1
        face = "#bbdbe0" if i in [1, 2] else "#edf1f4"
        ax.add_patch(Rectangle((x, y), 3, .72, facecolor=face, edgecolor="#496779", lw=.65))
        ax.text(x + 1.5, y + .36, label, ha="center", va="center")
        if col < 2:
            ax.annotate("", xy=(x + 3.4, y + .36), xytext=(x + 3, y + .36),
                        arrowprops={"arrowstyle": "->", "lw": .8})
    # Reading order wraps from the end of row one to the start of row two.
    ax.annotate("", xy=(1.5, 1.77), xytext=(8.3, 2.15),
                arrowprops={"arrowstyle": "->", "lw": .8})
    ax.text(5, .6, "Shaded boxes: DSP timer", ha="center")
    ax.text(5, .1, "Client timer: request to 2 frame callbacks", ha="center")
    ax.set(xlim=(-.05, 9.9), ylim=(0, 3.05))
    ax.axis("off")
    save(fig, "fig_boundaries_and_timing")


def main():
    for plot in [context, pairs, edges, spectral, runtime, schematic]:
        plot()
    (OUT / "publication_figure_layout.json").write_text(json.dumps({
        "column_width_inches": COLUMN, "full_width_inches": FULL,
        "minimum_font_points": 7.5, "label_font_points": 8,
        "format": "vector PDF with embedded TrueType fonts; 300 dpi poster PNG",
        "source": "saved CSV measurements only; no DSP or timing rerun",
        "context_log_axis": "exact zeros masked, not assigned a numerical floor",
        "edge_display_floor_uv": 1e-10,
    }, indent=2) + "\n")
    print("Redrew six publication figures from saved measurements.")


if __name__ == "__main__":
    main()
