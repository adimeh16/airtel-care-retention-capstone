import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------
# Paths and fixed assignment settings
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
AGENTS_PATH = ROOT / "data" / "agents.csv"
OUTPUT_DIR = ROOT / "outputs"

ALPHA = 0.05
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def save_csv(rows, filename, columns):
    """Write a CSV file into outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(OUTPUT_DIR / filename, index=False)


def city_tvd(sample, population):
    """
    Calculate total variation distance between city shares.

    TVD = 0.5 * sum(abs(sample_share - population_share))
    """
    sample_shares = sample["city"].value_counts(normalize=True)
    population_shares = population["city"].value_counts(normalize=True)

    all_cities = population_shares.index.union(sample_shares.index)

    sample_shares = sample_shares.reindex(all_cities, fill_value=0)
    population_shares = population_shares.reindex(all_cities, fill_value=0)

    return 0.5 * np.abs(sample_shares - population_shares).sum()


def write_json(data, filename):
    """Write JSON output."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

def load_data():
    tickets = pd.read_csv(
        TICKETS_PATH,
        dtype={"ticket_id": str, "city": str},
        keep_default_na=False,
    )

    # Convert resolution_hours to numeric.
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"],
        errors="coerce",
    )

    # Closed tickets have a non-empty resolution_hours.
    closed = tickets.loc[
        tickets["resolution_hours"].notna()
    ].copy()

    # Parse ticket creation dates.
    closed["created_at"] = pd.to_datetime(
        closed["created_at"],
        errors="coerce",
    )

    # Read the agents file for the paired test.
    agents = pd.read_csv(
        AGENTS_PATH,
        dtype={"agent_id": str},
        keep_default_na=False,
    )

    agents["hours_before"] = pd.to_numeric(
        agents["hours_before"],
        errors="raise",
    )

    agents["hours_after"] = pd.to_numeric(
        agents["hours_after"],
        errors="raise",
    )

    return tickets, closed, agents


# ---------------------------------------------------------
# Task 1: Descriptive statistics and outliers
# ---------------------------------------------------------

def calculate_descriptives_and_outliers(closed):
    values = closed["resolution_hours"]

    n = len(values)
    mean_value = values.mean()
    median_value = values.median()
    sample_std = values.std(ddof=1)
    population_std = values.std(ddof=0)
    skew_value = values.skew()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    descriptive_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": mean_value},
        {"metric": "median", "value": median_value},
        {"metric": "std_sample", "value": sample_std},
        {"metric": "std_population", "value": population_std},
        {"metric": "skew", "value": skew_value},
        {"metric": "q1", "value": q1},
        {"metric": "q3", "value": q3},
    ]

    save_csv(
        descriptive_rows,
        "descriptives.csv",
        ["metric", "value"],
    )

    iqr = q3 - q1

    outlier_rows = []

    # IQR upper-fence outlier counts.
    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr

        count = int((values > upper_fence).sum())

        outlier_rows.append(
            {
                "method": "IQR",
                "parameter": multiplier,
                "count": count,
            }
        )

    # Z-score outlier count using population standard deviation.
    z_scores = (values - mean_value) / population_std

    z_count = int((np.abs(z_scores) > 3).sum())

    outlier_rows.append(
        {
            "method": "z-score",
            "parameter": 3,
            "count": z_count,
        }
    )

    save_csv(
        outlier_rows,
        "outliers.csv",
        ["method", "parameter", "count"],
    )


# ---------------------------------------------------------
# Task 2: Sampling and the Central Limit Theorem
# ---------------------------------------------------------

def calculate_sampling(closed):
    population_mean = closed["resolution_hours"].mean()

    # Simple random sample.
    srs = closed.sample(
        400,
        random_state=7,
    )

    # Stratified sample by city.
    stratified = closed.groupby(
        "city",
        group_keys=False,
    ).sample(
        frac=400 / len(closed),
        random_state=7,
    )

    # Convenience sample: first 400 after sorting by city and ticket_id.
    convenience = closed.sort_values(
        ["city", "ticket_id"]
    ).head(400)

    samples = [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]

    sampling_rows = []

    for method, sample in samples:
        sample_mean = sample["resolution_hours"].mean()

        mean_error = abs(sample_mean - population_mean)

        tvd = city_tvd(sample, closed)

        sampling_rows.append(
            {
                "method": method,
                "n": len(sample),
                "mean_error": mean_error,
                "city_tvd": tvd,
            }
        )

    save_csv(
        sampling_rows,
        "sampling.csv",
        ["method", "n", "mean_error", "city_tvd"],
    )

    # CLT simulation:
    # 500 samples of size 50, with replacement.
    values = closed["resolution_hours"].to_numpy()

    rng = np.random.default_rng(42)

    sample_means = []

    for _ in range(500):
        sample = rng.choice(
            values,
            size=50,
            replace=True,
        )

        sample_means.append(sample.mean())

    sample_means = np.asarray(sample_means)

    empirical_sd_of_means = sample_means.std(ddof=1)

    population_std = values.std(ddof=0)

    theoretical_se = population_std / np.sqrt(50)

    ratio = empirical_sd_of_means / theoretical_se

    skew_of_means = pd.Series(sample_means).skew()

    skew_of_population = pd.Series(values).skew()

    clt_results = {
        "empirical_sd_of_means": empirical_sd_of_means,
        "theoretical_se": theoretical_se,
        "ratio": ratio,
        "skew_of_means": skew_of_means,
        "skew_of_population": skew_of_population,
    }

    write_json(clt_results, "clt.json")


# ---------------------------------------------------------
# Task 3: Five hypothesis tests
# ---------------------------------------------------------

def calculate_hypothesis_tests(closed, agents):
    rows = []

    # -------------------------
    # T1: One-sample t-test
    # H0: mean resolution time = 24
    # H1: mean resolution time != 24
    # -------------------------

    values = closed["resolution_hours"].to_numpy()

    n1 = len(values)
    mean1 = np.mean(values)
    std1 = np.std(values, ddof=1)

    t1_statistic = (mean1 - 24) / (std1 / np.sqrt(n1))

    t1_df = n1 - 1

    t1_p_value = 2 * stats.t.sf(
        abs(t1_statistic),
        df=t1_df,
    )

    rows.append(
        {
            "test_id": "T1",
            "description": "One-sample t-test: mean resolution hours against 24",
            "statistic": t1_statistic,
            "df": t1_df,
            "p_value": t1_p_value,
            "decision": (
                "reject_H0"
                if t1_p_value < ALPHA
                else "fail_to_reject_H0"
            ),
        }
    )

    # -------------------------
    # T2: Weekday vs weekend
    # H0: weekday and weekend means are equal
    # H1: weekday and weekend means differ
    # -------------------------

    weekday_mask = closed["created_at"].dt.day_of_week < 5

    weekday_values = closed.loc[
        weekday_mask,
        "resolution_hours",
    ].to_numpy()

    weekend_values = closed.loc[
        ~weekday_mask,
        "resolution_hours",
    ].to_numpy()

    n_weekday = len(weekday_values)
    n_weekend = len(weekend_values)

    mean_weekday = np.mean(weekday_values)
    mean_weekend = np.mean(weekend_values)

    std_weekday = np.std(weekday_values, ddof=1)
    std_weekend = np.std(weekend_values, ddof=1)

    standard_error = np.sqrt(
        (std_weekday ** 2 / n_weekday)
        + (std_weekend ** 2 / n_weekend)
    )

    t2_statistic = (
        mean_weekday - mean_weekend
    ) / standard_error

    # Assignment explicitly uses n1 + n2 - 2.
    t2_df = n_weekday + n_weekend - 2

    t2_p_value = 2 * stats.t.sf(
        abs(t2_statistic),
        df=t2_df,
    )

    rows.append(
        {
            "test_id": "T2",
            "description": "Two-sample t-test: weekday against weekend",
            "statistic": t2_statistic,
            "df": t2_df,
            "p_value": t2_p_value,
            "decision": (
                "reject_H0"
                if t2_p_value < ALPHA
                else "fail_to_reject_H0"
            ),
        }
    )

    # -------------------------
    # T3: Paired t-test
    # H0: mean hours_before - hours_after = 0
    # H1: mean difference != 0
    # -------------------------

    differences = (
        agents["hours_before"].to_numpy()
        - agents["hours_after"].to_numpy()
    )

    n3 = len(differences)

    mean_difference = np.mean(differences)
    std_difference = np.std(differences, ddof=1)

    t3_statistic = mean_difference / (
        std_difference / np.sqrt(n3)
    )

    t3_df = n3 - 1

    t3_p_value = 2 * stats.t.sf(
        abs(t3_statistic),
        df=t3_df,
    )

    rows.append(
        {
            "test_id": "T3",
            "description": "Paired t-test: agent hours before against after",
            "statistic": t3_statistic,
            "df": t3_df,
            "p_value": t3_p_value,
            "decision": (
                "reject_H0"
                if t3_p_value < ALPHA
                else "fail_to_reject_H0"
            ),
        }
    )

    # -------------------------
    # T4: One-way ANOVA
    # H0: four metro-city means are equal
    # H1: at least one city mean differs
    # -------------------------

    metro = closed.loc[
        closed["city"].isin(METRO_CITIES)
    ]

    city_groups = [
        metro.loc[
            metro["city"] == city,
            "resolution_hours",
        ].to_numpy()
        for city in METRO_CITIES
    ]

    f_statistic, t4_p_value = stats.f_oneway(
        *city_groups
    )

    # Between-groups degrees of freedom, as specified.
    t4_df = len(METRO_CITIES) - 1

    rows.append(
        {
            "test_id": "T4",
            "description": "One-way ANOVA: resolution hours across four metro cities",
            "statistic": f_statistic,
            "df": t4_df,
            "p_value": t4_p_value,
            "decision": (
                "reject_H0"
                if t4_p_value < ALPHA
                else "fail_to_reject_H0"
            ),
        }
    )

    # -------------------------
    # T5: Chi-square independence test
    # H0: city and channel mix are independent
    # H1: city and channel mix are associated
    # -------------------------

    contingency_table = pd.crosstab(
        metro["city"],
        metro["channel"],
    )

    chi2_statistic, t5_p_value, t5_df, expected = (
        stats.chi2_contingency(contingency_table)
    )

    rows.append(
        {
            "test_id": "T5",
            "description": "Chi-square independence: metro city against channel",
            "statistic": chi2_statistic,
            "df": t5_df,
            "p_value": t5_p_value,
            "decision": (
                "reject_H0"
                if t5_p_value < ALPHA
                else "fail_to_reject_H0"
            ),
        }
    )

    save_csv(
        rows,
        "hypothesis_tests.csv",
        [
            "test_id",
            "description",
            "statistic",
            "df",
            "p_value",
            "decision",
        ],
    )


# ---------------------------------------------------------
# Task 4: Confidence intervals for metro cities
# ---------------------------------------------------------

def calculate_confidence_intervals(closed):
    rows = []

    metro = closed.loc[
        closed["city"].isin(METRO_CITIES)
    ]

    for city in METRO_CITIES:
        values = metro.loc[
            metro["city"] == city,
            "resolution_hours",
        ].to_numpy()

        n = len(values)

        mean_value = np.mean(values)

        sample_std = np.std(values, ddof=1)

        standard_error = sample_std / np.sqrt(n)

        critical_value = stats.t.ppf(
            0.975,
            df=n - 1,
        )

        margin_of_error = (
            critical_value * standard_error
        )

        rows.append(
            {
                "city": city,
                "n": n,
                "mean": mean_value,
                "ci_low": mean_value - margin_of_error,
                "ci_high": mean_value + margin_of_error,
            }
        )

    save_csv(
        rows,
        "confidence_intervals.csv",
        ["city", "n", "mean", "ci_low", "ci_high"],
    )


# ---------------------------------------------------------
# Task 5: Simulated Type I error and power
# ---------------------------------------------------------

def calculate_error_rates(closed):
    original_values = closed[
        "resolution_hours"
    ].to_numpy()

    original_mean = original_values.mean()

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]

    rows = []

    for true_mean, sample_size in scenarios:
        # Shift the population to the requested true mean.
        shifted_population = (
            original_values
            + (true_mean - original_mean)
        )

        # A fresh generator is created for every scenario.
        rng = np.random.default_rng(11)

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1,
        )

        rejection_count = 0

        # Run 2,000 simulated studies.
        for _ in range(2000):
            sample = rng.choice(
                shifted_population,
                size=sample_size,
                replace=True,
            )

            sample_mean = np.mean(sample)

            sample_std = np.std(
                sample,
                ddof=1,
            )

            standard_error = sample_std / np.sqrt(
                sample_size
            )

            t_statistic = (
                sample_mean - 24
            ) / standard_error

            if abs(t_statistic) > critical_value:
                rejection_count += 1

        rejection_rate = rejection_count / 2000

        rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": rejection_rate,
            }
        )

    save_csv(
        rows,
        "error_rates.csv",
        ["true_mean", "sample_size", "rejection_rate"],
    )


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    tickets, closed, agents = load_data()

    print(f"Total ticket rows: {len(tickets)}")
    print(f"Closed tickets: {len(closed)}")
    print(f"Agents: {len(agents)}")

    calculate_descriptives_and_outliers(closed)

    calculate_sampling(closed)

    calculate_hypothesis_tests(
        closed,
        agents,
    )

    calculate_confidence_intervals(closed)

    calculate_error_rates(closed)

    print("\nPart C statistical outputs generated successfully.")


if __name__ == "__main__":
    main()