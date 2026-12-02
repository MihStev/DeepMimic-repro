"""Root pitch and height of policy rollouts against the reference (poster figure).

./run.sh python scripts/plot_flip.py --ref debug/<run>_ref.npz \
    --traj "run 1=debug/<run1>_sim.npz" --traj "run 2=debug/<run2>_sim.npz" --seconds 3.5 --out debug/poster/flip.png

Pitch is the angle of the root's up axis in the sagittal (x-z) plane, unwrapped; a backflip is -360° per cycle.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deepmimic.rotations import quat_rotate

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REF_COLOR, INK, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"


def load(path, seconds):
    d = np.load(path)
    fps = float(d["fps"])
    q = d["qpos"][: int(round(seconds * fps)) + 1]
    up = np.array([quat_rotate(x[3:7], np.array([0.0, 0.0, 1.0])) for x in q])
    pitch = np.degrees(np.unwrap(np.arctan2(up[:, 0], up[:, 2])))
    return np.arange(len(q)) / fps, pitch - pitch[0], q[:, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", required=True)
    parser.add_argument("--traj", action="append", required=True, help="label=path.npz")
    parser.add_argument("--seconds", type=float, default=3.5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK})
    fig, (ax_p, ax_h) = plt.subplots(2, 1, figsize=(8, 5.5), sharex=True, gridspec_kw={"hspace": 0.12})
    curves = [("reference", load(args.ref, args.seconds), REF_COLOR, (0, (4, 2)))]
    for i, item in enumerate(args.traj):
        label, path = item.split("=", 1)
        curves.append((label, load(path, args.seconds), SERIES[i], "-"))

    for label, (t, pitch, height), color, style in curves:
        ax_p.plot(t, pitch, color=color, lw=2, ls=style, label=label)
        ax_h.plot(t, height, color=color, lw=2, ls=style, label=label)

    ax_p.set_ylabel("root pitch (deg)\n← backward")
    ax_h.set_ylabel("root height (m)")
    ax_h.set_xlabel("time (s)")
    for ax in (ax_p, ax_h):
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, args.seconds)
    ax_p.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, ncol=len(curves), borderaxespad=0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
