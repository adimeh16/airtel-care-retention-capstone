import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap
)

ROOT = Path(__file__).resolve().parents[1]
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
FEATURES_PATH = ROOT / "outputs" / "subscriber_features.csv"

def load_tickets():
    df = pd.read_csv(TICKETS_PATH)

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )
    return df

def load_features():
    return pd.read_csv(FEATURES_PATH)

def assert_titles_contain_digits(fig):
    """
    Every Axes title must contain at least one digit.
    """

    assert len(fig.axes) > 0

    for ax in fig.axes:
        assert re.search(r"\d", ax.get_title()), (
            f"Axes title does not contain a digit: {ax.get_title()}"
        )

def test_chart_city_bar():
    tickets = load_tickets()
    fig = chart_city_bar(tickets)

    try:
        assert_titles_contain_digits(fig)
        ax = fig.axes[0]

        # Y-axis must start at zero.
        assert ax.get_ylim()[0] == 0

        # Bar chart must not have a legend.
        assert ax.get_legend() is None

        # Four metro-city bars are expected.
        assert len(ax.patches) == 4

    finally:
        plt.close(fig)

def test_chart_resolution_hist():
    tickets = load_tickets()
    fig = chart_resolution_hist(tickets)

    try:
        assert_titles_contain_digits(fig)
        ax = fig.axes[0]

        # Histogram must contain more than five patches.
        assert len(ax.patches) > 5

    finally:
        plt.close(fig)

def test_chart_corr_heatmap():
    features = load_features()
    fig = chart_corr_heatmap(features)

    try:
        assert_titles_contain_digits(fig)
        ax = fig.axes[0]

        # Heatmap must contain plotted data.
        assert len(ax.images) == 1

    finally:
        plt.close(fig)