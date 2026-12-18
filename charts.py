import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(tickets):
    """
    Keep only tickets with valid resolution hours.
    """
    df = tickets.copy()

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    df = df.dropna(subset=["resolution_hours"])

    return df


def chart_city_bar(tickets):
    """
    Bar chart showing mean resolution hours
    across the four metro cities.
    """

    df = load_closed_tickets(tickets)

    metro = df[df["city"].isin(METRO_CITIES)]

    city_means = (
        metro.groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    overall_mean = metro["resolution_hours"].mean()

    fig, ax = plt.subplots(figsize=(9, 5))

    city_means.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        f"Mean resolution hours across 4 metro cities "
        f"(overall mean = {overall_mean:.2f} hours)"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution hours")

    # Required: y-axis must start at zero.
    ax.set_ylim(bottom=0)

    # Required: no legend.
    legend = ax.get_legend()

    if legend is not None:
        legend.remove()

    ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets):
    """
    Histogram showing the distribution
    of closed-ticket resolution hours.
    """

    df = load_closed_tickets(tickets)

    values = df["resolution_hours"]

    mean_hours = values.mean()
    median_hours = values.median()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
        edgecolor="black"
    )

    ax.set_title(
        f"Distribution of resolution hours "
        f"(n = {len(values)}, mean = {mean_hours:.2f} hours)"
    )

    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Number of tickets")

    fig.tight_layout()

    return fig


def chart_corr_heatmap(features):
    """
    Correlation heatmap for numeric subscriber features.
    """

    df = features.copy()

    # Keep numeric columns only.
    numeric_df = df.select_dtypes(include="number")

    # Remove identifier columns if present.
    identifier_columns = [
        "subscriber_id",
        "customer_id",
        "id"
    ]

    numeric_df = numeric_df.drop(
        columns=[
            col for col in identifier_columns
            if col in numeric_df.columns
        ],
        errors="ignore"
    )

    if numeric_df.empty:
        raise ValueError(
            "No numeric subscriber features available for correlation."
        )

    correlation = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 7))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(correlation.columns)

    ax.set_title(
        f"Subscriber feature correlation heatmap "
        f"({len(correlation.columns)} numeric features)"
    )

    # Display correlation values inside the heatmap.
    for i in range(len(correlation.columns)):
        for j in range(len(correlation.columns)):
            value = correlation.iloc[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    fig.tight_layout()

    return fig