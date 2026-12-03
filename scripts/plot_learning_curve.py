"""Learning curves from eval_suite.py CSVs: normalized return and flip success rate vs. training samples.

./run.sh python scripts/plot_learning_curve.py --curve "run 3=runs/<run3>/eval/curve.csv" \
    --curve "run 2=runs/<run2>/eval/curve.csv" --out debug/poster/learning_curve.png

Bands: bootstrap 95% CI of the mean NR, Wilson 95% CI of the flip success rate (RSI episodes).
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_suite import summarize  # noqa: E402
from plot_flip import GRID, INK, MUTED, SERIES  # noqa: E402

PAPER_NR = 0.729


def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("samples", "fell", "flips", "flips_ok", "episode", "seed"):
                r[k] = int(r[k])
            for k in ("nr", "start", "seconds"):
                r[k] = float(r[k])
            for k in ("fall_time", "r_pose", "r_vel", "r_ee", "r_com", "r_root"):
                r[k] = float(r[k]) if r[k] != "" else ""
            rows.append(r)
    return summarize(rows), rows[0]["seconds"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--curve", action="append", required=True, help="label=path.csv")
    parser.add_argument("--curriculum-end", type=float, default=32.0, help="M samples; 0 hides the marker")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, (ax_nr, ax_flip) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"hspace": 0.12})
    seconds = None
    for i, item in enumerate(args.curve):
        label, path = item.split("=", 1)
        summary, seconds = load(path)
        x = [s["samples"] / 1e6 for s in summary]
        color = SERIES[i]
        ax_nr.plot(x, [s["nr"] for s in summary], color=color, lw=2, label=label)
        ax_nr.fill_between(x, [s["nr_lo"] for s in summary], [s["nr_hi"] for s in summary], color=color,
                           alpha=0.18, lw=0)
        ax_flip.plot(x, [100 * s["flip_rate"] for s in summary], color=color, lw=2, label=label)
        ax_flip.fill_between(x, [100 * s["flip_lo"] for s in summary], [100 * s["flip_hi"] for s in summary],
                             color=color, alpha=0.18, lw=0)

    ax_nr.axhline(PAPER_NR, color=INK, lw=1.2, ls=(0, (4, 2)), label=f"paper ({PAPER_NR})")
    if args.curriculum_end:
        for ax in (ax_nr, ax_flip):
            ax.axvline(args.curriculum_end, color=MUTED, lw=1, ls=":")
        ax_flip.annotate("curriculum ends (runs 2, 3)", (args.curriculum_end, 4), xytext=(4, 0), textcoords="offset points",
                         color=MUTED, fontsize=9)
    ax_nr.set_ylabel(f"normalized return\n({seconds:g} s episodes)")
    ax_flip.set_ylabel("successful flips (%)")
    ax_flip.set_xlabel("training samples (millions)")
    ax_nr.set_ylim(0, 1)
    ax_flip.set_ylim(0, 102)
    for ax in (ax_nr, ax_flip):
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(left=0)
    ax_nr.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=len(args.curve) + 1,
                 borderaxespad=0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
