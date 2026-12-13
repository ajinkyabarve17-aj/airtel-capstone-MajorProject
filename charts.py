"""Part C, Task 5: three chart functions. Each returns a matplotlib Figure; nothing is ever saved to disk.
Every title states the finding with its number, so the tests can check that a number is there."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    """Mean resolution hours of the four metro cities, as bars starting at zero."""
    closed = _closed(tickets)
    means = closed[closed["city"].isin(METROS)].groupby("city")["resolution_hours"].mean().reindex(METROS)
    worst = means.idxmax()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color=["#9aa5b1" if c != worst else "#c0392b" for c in means.index])
    ax.set_ylim(0, means.max() * 1.15)
    ax.set_ylabel("Mean resolution hours (closed tickets)")
    ax.set_title("%s is slowest: %.1f h mean vs %.1f h in %s" % (
        worst, means.max(), means.min(), means.idxmin()))
    return fig


def chart_resolution_hist(tickets):
    """Distribution of resolution hours of closed tickets."""
    h = _closed(tickets)["resolution_hours"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(h, bins=40, color="#4a6fa5")
    ax.axvline(h.median(), color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Tickets")
    ax.set_title("Right-skewed: median %.1f h, but %.0f%% of tickets take over 48 h" % (
        h.median(), 100 * (h > 48).mean()))
    return fig


def chart_corr_heatmap(features):
    """Correlation matrix of the numeric columns of the feature table."""
    num = features.select_dtypes(include=[np.number])
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    # retention_offer_declined is recorded during cancellation (a leak, see Part D), so it is not the finding
    churn_corr = (corr["churned"].drop(["churned", "retention_offer_declined"], errors="ignore")
                  if "churned" in corr else pd.Series(dtype=float))
    if len(churn_corr):
        top = churn_corr.abs().idxmax()
        ax.set_title("Strongest link to churn: %s (r = %.2f)" % (top, churn_corr[top]))
    else:
        ax.set_title("Correlation of %d numeric features" % len(corr.columns))
    return fig
