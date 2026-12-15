import hashlib
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all


# --------------------------------------------------
# FILE PATHS AND REQUIRED OUTPUT COLUMNS
# --------------------------------------------------

SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid"
]

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text"
]

AUDIT_CHECKS = [
    "rows",
    "exact_duplicate_rows",
    "key_duplicate_rows_after_exact",
    "missing_tenure_months",
    "missing_monthly_charges_inr",
    "missing_support_calls_30d",
    "missing_plan_id",
    "contract_distinct_raw",
    "city_distinct_raw",
    "tenure_out_of_range",
    "monthly_charges_not_positive",
    "billing_total_mismatch",
    "unparseable_signup_date",
    "unknown_plan_id"
]


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def is_missing(value):
    """Return True if value is NaN, empty, or a common null-like string."""
    if pd.isna(value):
        return True
    return str(value).strip().lower() in ("", "na", "null", "none")


def read_csv(path):
    """Load CSV as raw strings without auto-converting NA tokens."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def normalize_text(df):
    """Strip leading/trailing whitespace and collapse internal spaces across all columns."""
    df = df.copy()
    for column in df.columns:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    return df


def clean_missing_values(df):
    """Replace missing tokens with pd.NA across all columns except cancellation_reason."""
    df = df.copy()
    for column in df.columns:
        # Empty cancellation_reason is valid for non-churned subscribers.
        if column == "cancellation_reason":
            continue
        df[column] = df[column].apply(
            lambda value: pd.NA if is_missing(value) else value
        )
    return df


def numeric_series(series):
    """Convert Series to numeric, coercing unparseable values to NaN."""
    return pd.to_numeric(series, errors="coerce")


def write_csv(df, path):
    """Ensure parent directories exist and save DataFrame to CSV without row index."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


# --------------------------------------------------
# TASK 1: SUBSCRIBER AUDIT
# --------------------------------------------------

def subscriber_audit():
    """Run data quality audit checks on raw subscriber records and export report."""
    raw = read_csv("data/raw_subscribers.csv")
    plans = read_csv("data/plans.csv")

    checks = {}
    checks["rows"] = len(raw)
    checks["exact_duplicate_rows"] = int(raw.duplicated().sum())

    without_exact = raw.drop_duplicates()
    checks["key_duplicate_rows_after_exact"] = int(
        without_exact.duplicated(subset=["subscriber_id"]).sum()
    )

    # Count missing values across critical columns.
    for column in [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "plan_id"
    ]:
        missing = raw[column].apply(is_missing)
        checks["missing_" + column] = int(missing.sum())

    checks["contract_distinct_raw"] = int(raw["contract"].nunique())
    checks["city_distinct_raw"] = int(raw["city"].nunique())

    tenure = numeric_series(raw["tenure_months"])
    charges = numeric_series(raw["monthly_charges_inr"])
    total = numeric_series(raw["total_billed_inr"])

    checks["tenure_out_of_range"] = int(((tenure < 1) | (tenure > 72)).sum())
    checks["monthly_charges_not_positive"] = int((charges <= 0).sum())

    # Check if total_billed_inr matches tenure * monthly_charges_inr within 0.01 tolerance.
    valid_for_billing = tenure.between(1, 72) & (charges > 0) & total.notna()
    billing_mismatch = (total - tenure * charges).abs() > 0.01
    checks["billing_total_mismatch"] = int((valid_for_billing & billing_mismatch).sum())

    signup_dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    checks["unparseable_signup_date"] = int(signup_dates.isna().sum())

    known_plans = set(plans["plan_id"])
    unknown_plan = ~raw["plan_id"].apply(is_missing) & ~raw["plan_id"].isin(known_plans)
    checks["unknown_plan_id"] = int(unknown_plan.sum())

    audit_df = pd.DataFrame({
        "check": AUDIT_CHECKS,
        "value": [checks[name] for name in AUDIT_CHECKS]
    })
    write_csv(audit_df, "outputs/audit_report.csv")


# --------------------------------------------------
# TASK 2: CLEAN SUBSCRIBER DATA
# --------------------------------------------------

def clean_subscribers():
    """Deduplicate, standardize, validate, and impute raw subscriber records."""
    raw = read_csv("data/raw_subscribers.csv")
    plans = read_csv("data/plans.csv")

    # Keep the original file order for duplicate tie-breaking.
    raw["_file_order"] = range(len(raw))

    # Normalize text and missing values.
    df = normalize_text(raw)
    df = clean_missing_values(df)

    # Name, phone, contract and city.
    df["name"] = df["name"].str.title()
    df["phone"] = (
        df["phone"]
        .fillna("")
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # Drop exact duplicates.
    before_exact = len(df)
    df = df.drop(columns=["_file_order"]).drop_duplicates()
    exact_duplicates_dropped = before_exact - len(df)

    # Restore file order for latest-record tie-breaking.
    # The retained duplicate rows are in their original order.
    df["_file_order"] = range(len(df))

    # Keep the latest last_updated for repeated subscriber IDs.
    # If dates tie, keep the later row.
    before_key = len(df)
    df = df.sort_values(["last_updated", "_file_order"], kind="stable")
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_key_duplicates_dropped = before_key - len(df)

    # Reject missing or unknown plans.
    known_plans = set(plans["plan_id"])
    missing_plan = df["plan_id"].apply(is_missing)
    unknown_plan = ~missing_plan & ~df["plan_id"].isin(known_plans)

    rejected_subscribers = []
    for _, row in df[missing_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })
    for _, row in df[unknown_plan].iterrows():
        rejected_subscribers.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    df = df[~(missing_plan | unknown_plan)].copy()

    # Convert numeric columns.
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]
    for column in numeric_columns:
        df[column] = numeric_series(df[column])

    # Invalid tenure and non-positive charges become missing.
    invalid_tenure = (df["tenure_months"] < 1) | (df["tenure_months"] > 72)
    invalid_charges = df["monthly_charges_inr"] <= 0
    df.loc[invalid_tenure, "tenure_months"] = np.nan
    df.loc[invalid_charges, "monthly_charges_inr"] = np.nan

    # Record which values need imputation.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    # Impute tenure and support calls using overall medians.
    tenure_median = df["tenure_months"].median()
    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)

    support_median = df["support_calls_30d"].median()
    df["support_calls_30d"] = df["support_calls_30d"].fillna(support_median)

    # Impute monthly charges using the median of the same plan.
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # Parse signup dates.
    parsed_dates = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # Billing mismatch: exclude rows with imputed tenure or charges.
    billing_mismatch = (
        (df["total_billed_inr"] - df["tenure_months"] * df["monthly_charges_inr"]).abs() > 0.01
    )
    eligible_for_billing = (
        ~df["tenure_months_imputed"]
        & ~df["monthly_charges_inr_imputed"]
        & df["total_billed_inr"].notna()
    )
    df["billing_mismatch"] = eligible_for_billing & billing_mismatch

    # Write integer columns as integers.
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]
    for column in integer_columns:
        df[column] = df[column].astype(int)

    # Boolean bookkeeping columns.
    boolean_columns = [
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]
    for column in boolean_columns:
        df[column] = df[column].astype(bool)

    # Sort and select exactly the required columns.
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df = df[SUBSCRIBER_COLUMNS]
    write_csv(df, "data/clean/subscribers.csv")

    return {
        "df": df,
        "exact_duplicates_dropped": exact_duplicates_dropped,
        "stale_key_duplicates_dropped": stale_key_duplicates_dropped,
        "rejected_subscribers": rejected_subscribers,
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum())
    }


# --------------------------------------------------
# TASK 3: CLEAN TICKETS
# --------------------------------------------------

def clean_tickets(clean_subscriber_ids):
    """Fetch support tickets from mock API, clean fields, and filter out orphan subscriber IDs."""
    api = MockTicketAPI()

    # Fetch all paginated ticket records without artificial delay.
    tickets, _ = fetch_all(api, per_page=50, sleep=lambda seconds: None)
    tickets_df = pd.DataFrame(tickets, columns=TICKET_COLUMNS)
    tickets_df = normalize_text(tickets_df)

    # Keep resolution_hours empty for open tickets.
    tickets_df["resolution_hours"] = tickets_df["resolution_hours"].replace({
        "": pd.NA,
        "NA": pd.NA,
        "null": pd.NA,
        "None": pd.NA
    })
    tickets_df["resolution_hours"] = pd.to_numeric(
        tickets_df["resolution_hours"],
        errors="coerce"
    )

    # Parse created_at.
    tickets_df["created_at"] = pd.to_datetime(
        tickets_df["created_at"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d %H:%M:%S")

    # Reject tickets for subscribers not in clean subscribers.
    orphan_tickets = tickets_df[~tickets_df["subscriber_id"].isin(clean_subscriber_ids)]
    rejected = []
    for _, row in orphan_tickets.iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    tickets_df = tickets_df[tickets_df["subscriber_id"].isin(clean_subscriber_ids)].copy()
    tickets_df = tickets_df.sort_values("ticket_id").reset_index(drop=True)
    tickets_df = tickets_df[TICKET_COLUMNS]
    write_csv(tickets_df, "data/clean/tickets.csv")

    return tickets_df, rejected


# --------------------------------------------------
# TASK 4: CLEAN MONTHLY USAGE
# --------------------------------------------------

def clean_monthly_usage(clean_subscriber_ids):
    """Clean monthly usage records and remove rows linked to unknown or rejected subscribers."""
    usage = read_csv("data/monthly_usage.csv")
    usage = normalize_text(usage)

    # Identify usage rows without a matching valid subscriber.
    orphan_usage = usage[~usage["subscriber_id"].isin(clean_subscriber_ids)]
    rejected = []
    for _, row in orphan_usage.iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": str(row["subscriber_id"]) + "|" + str(row["month"]),
            "reason": "orphan_subscriber"
        })

    usage = usage[usage["subscriber_id"].isin(clean_subscriber_ids)].copy()
    usage = usage.sort_values(["subscriber_id", "month"]).reset_index(drop=True)
    write_csv(usage, "data/clean/monthly_usage.csv")

    return usage, rejected


# --------------------------------------------------
# TASK 5: IMPUTATION EXPERIMENT
# --------------------------------------------------

def imputation_experiment(clean_df):
    """Compare MAE of global mean, global median, and plan median imputation on 200 valid rows."""
    raw = read_csv("data/raw_subscribers.csv")
    raw = normalize_text(raw)

    # Determine which raw charges were originally valid.
    raw["monthly_charges_numeric"] = numeric_series(raw["monthly_charges_inr"])
    raw_valid = raw[
        raw["monthly_charges_numeric"].notna() & (raw["monthly_charges_numeric"] > 0)
    ].copy()

    # Use the latest raw record for each subscriber.
    raw_valid = raw_valid.drop_duplicates(subset=["subscriber_id"], keep="last")
    valid_ids = set(raw_valid["subscriber_id"])

    experiment_df = clean_df[clean_df["subscriber_id"].isin(valid_ids)].copy()
    experiment_df = experiment_df.sort_values("subscriber_id").reset_index(drop=True)
    actual = experiment_df["monthly_charges_inr"].astype(float)

    # Select the same 200 positions on every run.
    rng = random.Random(7)
    selected_positions = rng.sample(range(len(experiment_df)), 200)
    selected = experiment_df.iloc[selected_positions].copy()
    remaining = experiment_df.drop(index=selected.index)

    # Global mean and median from remaining rows.
    global_mean = remaining["monthly_charges_inr"].mean()
    global_median = remaining["monthly_charges_inr"].median()

    # Plan median from remaining rows.
    plan_medians = remaining.groupby("plan_id")["monthly_charges_inr"].median()

    actual_selected = selected["monthly_charges_inr"].astype(float)
    predictions = {
        "global_mean": pd.Series(global_mean, index=selected.index),
        "global_median": pd.Series(global_median, index=selected.index),
        "plan_median": selected["plan_id"].map(plan_medians)
    }

    # Calculate Mean Absolute Error (MAE) for each imputation strategy.
    results = []
    for strategy, predicted in predictions.items():
        mae = (actual_selected - predicted).abs().mean()
        results.append({
            "strategy": strategy,
            "mae_inr": round(float(mae), 2)
        })

    result_df = pd.DataFrame(results, columns=["strategy", "mae_inr"])
    write_csv(result_df, "outputs/imputation_experiment.csv")


# --------------------------------------------------
# TASK 6: FULL CLEANING RUN
# --------------------------------------------------

def full_cleaning_run():
    """Execute end-to-end cleaning for subscribers, tickets, and usage, and log rejected rows."""
    subscriber_result = clean_subscribers()
    subscribers = subscriber_result["df"]
    clean_ids = set(subscribers["subscriber_id"])

    tickets, rejected_tickets = clean_tickets(clean_ids)
    usage, rejected_usage = clean_monthly_usage(clean_ids)

    # Consolidate all rejected records across entities into one report.
    rejected_rows = (
        subscriber_result["rejected_subscribers"]
        + rejected_tickets
        + rejected_usage
    )
    rejected_df = pd.DataFrame(
        rejected_rows,
        columns=["entity", "record_id", "reason"]
    )
    write_csv(rejected_df, "outputs/rejected_rows.csv")

    return {
        **subscriber_result,
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage)
    }


# --------------------------------------------------
# TASK 7: REPEATABILITY AND SHA256
# --------------------------------------------------

def file_sha256(path):
    """Compute and return the hexadecimal SHA-256 checksum of a file."""
    sha = hashlib.sha256()
    # Read file in 4KB chunks to handle large files safely.
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha.update(chunk)
    return sha.hexdigest()


def main():
    """Orchestrate audit, deterministic pipeline runs, imputation test, and summary logging."""
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)

    # First step: audit raw subscribers.
    subscriber_audit()

    # First complete cleaning run.
    first_run = full_cleaning_run()
    sha256_run1 = file_sha256("data/clean/subscribers.csv")

    # Second complete cleaning run.
    second_run = full_cleaning_run()
    sha256_run2 = file_sha256("data/clean/subscribers.csv")

    # Imputation experiment.
    imputation_experiment(second_run["df"])

    # Final clean log.
    clean_log = {
        "exact_duplicates_dropped": second_run["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": second_run["stale_key_duplicates_dropped"],
        "rejected_subscribers": len(second_run["rejected_subscribers"]),
        "imputed_tenure_months": second_run["imputed_tenure_months"],
        "imputed_monthly_charges_inr": second_run["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": second_run["imputed_support_calls_30d"],
        "billing_mismatch_flagged": second_run["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": second_run["signup_date_invalid_flagged"],
        "subscribers_out": len(second_run["df"]),
        "tickets_out": second_run["tickets_out"],
        "usage_rows_out": second_run["usage_rows_out"],
        "rejected_tickets": second_run["rejected_tickets"],
        "rejected_usage_rows": second_run["rejected_usage_rows"],
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    with open("outputs/clean_log.json", "w", encoding="utf-8") as file:
        json.dump(clean_log, file, indent=4)


if __name__ == "__main__":
    main()