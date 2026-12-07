"""Figures for the report, built from outputs/metrics/results_folds.csv.

Only aggregated metrics are plotted (no participant records).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Fixed categorical order (one colour per model, never re-assigned)
MODEL_STYLE = {
    "calendar": dict(color="#257de0", marker="o", label="Calendar"),
    "logistic": dict(color="#f47230", marker="s", label="Logistic regression"),
    "boosting": dict(color="#00b894", marker="D", label="Gradient boosting"),
}
TEXT = "#2b2b2b"
MUTED = "#6e6e6e"
GRID = "#e6e6e6"
BASE_RATE = "#9c9c9c"


def _style_axes(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def _end_label(ax, x, y, text, color):
    """Direct label at the end of a line (marker and colour give identity)."""
    ax.annotate(
        text,
        (x, y),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        fontsize=10,
        color=TEXT,
    )
    ax.plot([], [], color=color)  # keeps the colour cycle untouched


def load_cv(folds_csv, only_complete=True):
    """Cross-validation rows only (the test fold is never plotted here)."""
    df = pd.read_csv(folds_csv)
    df = df[df["fold"].astype(str).str.startswith("cv_")]
    return df[df["only_complete"] == only_complete]


def plot_horizon_comparison(folds_csv, out_path, only_complete=True, metric="pr_auc"):
    """Two panels sharing the horizon axis (no dual y-axis):

    (a) metric vs horizon for each model, truncated cycles excluded,
        with the base rate (random model) as a reference line;
    (b) gain over the calendar, paired fold by fold, for truncated cycles
        excluded (solid) and kept (dashed).
    Error bars = standard deviation over the cross-validation folds.
    """
    cv = load_cv(folds_csv, only_complete)
    keys = ["horizon", "exclude_truncated_first", "fold"]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 5.2))

    # ---- (a) absolute metric, truncated cycles excluded ----
    main = cv[cv["exclude_truncated_first"]]
    for model, st in MODEL_STYLE.items():
        g = main[main["model"] == model].groupby("horizon")[metric].agg(["mean", "std"])
        if g.empty:
            continue
        ax_a.errorbar(
            g.index,
            g["mean"],
            yerr=g["std"],
            color=st["color"],
            marker=st["marker"],
            markersize=6,
            linewidth=2,
            capsize=3,
            label=st["label"],
        )
        _end_label(ax_a, g.index[-1], g["mean"].iloc[-1], st["label"], st["color"])
    base = main.groupby("horizon")["base_rate"].mean()
    ax_a.plot(
        base.index,
        base.values,
        color=BASE_RATE,
        linestyle=":",
        linewidth=2,
        label="Random model (base rate)",
    )
    _end_label(ax_a, base.index[-1], base.iloc[-1], "Random", BASE_RATE)
    ax_a.set_xlabel("Prediction horizon (days)")
    ax_a.set_ylabel(metric.replace("_", " ").upper())
    ax_a.set_title("(a) Performance by horizon", loc="left", color=TEXT, fontsize=12)
    ax_a.set_ylim(0, 1)

    # ---- (b) paired gain over the calendar ----
    cal = cv[cv["model"] == "calendar"][keys + [metric]].rename(columns={metric: "cal"})
    for model, st in MODEL_STYLE.items():
        if model == "calendar":
            continue
        m = cv[cv["model"] == model][keys + [metric]].merge(cal, on=keys)
        m["gain"] = m[metric] - m["cal"]
        for excluded, ls, dx in [(True, "-", -0.06), (False, "--", 0.06)]:
            g = m[m["exclude_truncated_first"] == excluded].groupby("horizon")["gain"]
            g = g.agg(["mean", "std"])
            if g.empty:
                continue
            tag = "truncated excluded" if excluded else "truncated kept"
            # small horizontal offset so the two settings do not hide each other
            ax_b.errorbar(
                g.index + dx,
                g["mean"],
                yerr=g["std"],
                color=st["color"],
                marker=st["marker"],
                markersize=6,
                linewidth=2,
                capsize=3,
                linestyle=ls,
                label=f"{st['label']} ({tag})",
            )
    ax_b.axhline(0, color=MUTED, linewidth=1)
    ax_b.set_xlabel("Prediction horizon (days)")
    ax_b.set_ylabel(f"{metric.replace('_', ' ').upper()} gain over calendar")
    ax_b.set_title("(b) Gain over the calendar", loc="left", color=TEXT, fontsize=12)

    horizons = sorted(cv["horizon"].unique())
    for ax in (ax_a, ax_b):
        _style_axes(ax)
        ax.set_xticks(horizons)
        ax.set_xlim(min(horizons) - 0.3, max(horizons) + 1.2)
    for ax in (ax_a, ax_b):  # legends below the plots, away from the data
        ax.legend(
            frameon=False,
            fontsize=9,
            labelcolor=TEXT,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
        )

    subset = "complete participants" if only_complete else "all participants"
    fig.suptitle(
        f"Cross-validation on the lab folds ({subset})",
        x=0.01,
        ha="left",
        color=MUTED,
        fontsize=10,
    )
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    return fig


def horizon_table(folds_csv, only_complete=True, metric="pr_auc"):
    """Table view of the same numbers (mean ± std), for the report appendix."""
    cv = load_cv(folds_csv, only_complete)
    g = cv.groupby(["exclude_truncated_first", "horizon", "model"])[metric]
    t = g.agg(["mean", "std"])
    t = t["mean"].map("{:.3f}".format) + " ± " + t["std"].map("{:.3f}".format)
    return t.unstack("model")
