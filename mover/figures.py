"""Draws the figures of the README from the results: python -m mover.figures"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrow, Rectangle

from mover import HOME, Value

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#008a17"
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
BLUES = LinearSegmentedColormap.from_list("blues", RAMP)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 11,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
        "savefig.dpi": 160, "savefig.bbox": "tight", "savefig.pad_inches": 0.15,
    }
)  # fmt: skip


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_map(out, scene="box", goal=(1.5, 0.0), reach=2.4, step=0.05):
    """What the network says for a robot that stands still and looks at the object."""
    value = Value(str(HOME / "models" / f"{scene}.bin"))
    places = np.arange(-reach, reach + step / 2, step)
    seconds = np.full((len(places), len(places)), np.nan)
    for i, y in enumerate(places):
        for j, x in enumerate(places):
            if max(abs(x), abs(y)) < 0.72:  # there is no room for a robot
                continue
            situation = np.zeros(15)
            situation[:4] = x, y, np.arctan2(-y, -x), 0.75
            seconds[i, j] = value.seconds_left(situation, goal)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    bare(ax)
    levels = np.arange(2, np.nanmax(seconds) + 2, 2)
    colors = ax.contourf(places, places, seconds, levels=levels, cmap=BLUES, extend="both")
    lines = ax.contour(places, places, seconds, levels=levels, colors="white", linewidths=0.8)
    ax.clabel(lines, fmt="%d s", fontsize=8, colors="white")
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, facecolor=ORANGE, edgecolor="white", lw=1.5))
    ax.text(0, 0, scene, ha="center", va="center", color="white", fontsize=11)
    ax.add_patch(
        Rectangle(
            (goal[0] - 0.3, goal[1] - 0.3), 0.6, 0.6, facecolor="none", edgecolor="white", lw=2
        )
    )
    ax.text(*goal, "goal", ha="center", va="center", color="white", fontsize=10)
    ax.add_patch(
        FancyArrow(0.52, 0, 0.5, 0, width=0.03, head_width=0.13, head_length=0.12, color=INK)
    )
    bar = fig.colorbar(colors, ax=ax, shrink=0.8, pad=0.03)
    bar.outline.set_visible(False)
    bar.set_label("seconds until the job is done")
    fig.savefig(out)
    plt.close(fig)
    return seconds


def read(file, **wanted):
    """The rows of a results file in which these columns have these values."""
    with open(file) as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if all(r[key] == str(value) for key, value in wanted.items())]


def share_done(rows):
    return np.mean([row["done"] == "True" for row in rows]) if rows else np.nan


def draw_directions(out, file, scenes, planners):
    """Seen from above: which goals does the robot get the object to?"""
    fig, axes = plt.subplots(
        len(scenes),
        len(planners),
        figsize=(2.55 * len(planners), 2.75 * len(scenes)),
        squeeze=False,
    )
    for scene, line in zip(scenes, axes, strict=True):
        for (planner, title), ax in zip(planners.items(), line, strict=True):
            bare(ax)
            rows = read(file, scene=scene, planner=planner)
            for direction in range(0, 360, 45):
                share = share_done([r for r in rows if r["direction"] == str(direction)])
                x, y = 1.5 * np.cos(np.radians(direction)), 1.5 * np.sin(np.radians(direction))
                color = BLUES(share) if share > 0 else "#efefef"
                ax.add_patch(Rectangle((x - 0.3, y - 0.3), 0.6, 0.6, facecolor=color))
                ax.text(
                    x, y, f"{100 * share:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if share > 0.35 else INK,
                )  # fmt: skip
            ax.add_patch(Rectangle((-0.42, -0.42), 0.84, 0.84, facecolor=ORANGE))
            ax.text(0, 0, scene, ha="center", va="center", color="white", fontsize=9)
            ax.plot(-0.72, 0, marker=(3, 0, -90), ms=9, color=INK)  # the robot, looking ahead
            ax.set_xlim(-1.95, 1.95)
            ax.set_ylim(-1.95, 1.95)
            if scene == scenes[0]:
                ax.set_title(title, loc="center", fontsize=10, pad=8)
            ax.text(
                0, -2.12, f"{100 * share_done(rows):.0f}% of {len(rows)} jobs", ha="center",
                va="top", fontsize=9, color=MUTED,
            )  # fmt: skip
    fig.subplots_adjust(wspace=0.12, hspace=0.18)
    fig.savefig(out)
    plt.close(fig)


def draw_simulation(out, sweep, directions):
    """How many of the eight goals does it reach, with more and more simulation?"""
    lines = {
        "network": ("with the value network", BLUE, -32, read(sweep, planner="network")),
        "small": (
            "with the paper's costs", ORANGE, -24,
            read(sweep, planner="small") + read(directions, scene="box", planner="paper_fast"),
        ),
    }  # fmt: skip
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for label, color, below, rows in lines.values():
        amounts = sorted({float(row["simulated"]) for row in rows})
        shares = [
            100 * share_done([row for row in rows if float(row["simulated"]) == amount])
            for amount in amounts
        ]
        ax.plot(
            amounts, shares, color=color, lw=2, marker="o", ms=7, markeredgecolor="white",
            markeredgewidth=1.5, clip_on=False, zorder=3,
        )  # fmt: skip
        ax.annotate(
            label, (amounts[len(amounts) // 2], shares[-1]), xytext=(0, below), ha="center",
            textcoords="offset points", color=color, fontsize=10,
        )  # fmt: skip
    ax.set_xscale("log")
    ticks = [10, 30, 100, 300, 1000]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25), [f"{p}%" for p in range(0, 101, 25)])
    ax.set_xlabel("seconds of robot simulated for every second that passes")
    ax.set_title("Boxes that reach a goal in any of the eight directions")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HOME / "results")
    parser.add_argument("--out", type=Path, default=HOME / "docs")
    o = parser.parse_args()
    o.out.mkdir(exist_ok=True)
    draw_map(o.out / "map.png")
    draw_directions(
        o.out / "directions.png",
        o.results / "directions.csv",
        ["box", "chair", "table"],
        {
            "straight": "Walks straight ahead",
            "paper_fast": "The paper's planner",
            "small": "The same with\n17 times less simulation",
            "network": "With the value network and\n17 times less simulation",
        },
    )
    draw_simulation(
        o.out / "simulation.png", o.results / "simulation.csv", o.results / "directions.csv"
    )
