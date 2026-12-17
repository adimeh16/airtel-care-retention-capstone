import re
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DB_PATH = "data/care.db"
SQL_PATH = "queries.sql"
OUTPUT_DIR = Path("outputs")
TOLERANCE = 0.01 + 1e-9

def load_named_queries():
    text = Path(SQL_PATH).read_text(encoding="utf-8")
    parts = re.split(
        r"^-- name: (\w+)\s*$",
        text,
        flags=re.MULTILINE,
    )

    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def load_data(con):
    subscribers = pd.read_sql_query(
        "SELECT * FROM subscribers", con
    )
    plans = pd.read_sql_query(
        "SELECT * FROM plans", con
    )
    tickets = pd.read_sql_query(
        "SELECT * FROM tickets", con
    )
    usage = pd.read_sql_query(
        "SELECT * FROM monthly_usage", con
    )

    return subscribers, plans, tickets, usage

# ---------------------------------------------------------
# Pandas versions of q02, q03, q05, q07 and q08
# ---------------------------------------------------------
def pandas_q02(subscribers, plans):
    merged = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner",
    )

    result = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churned_count=("churned", "sum"),
        )
        .reset_index()
    )

    result["avg_charges_inr"] = result[
        "avg_charges_inr"
    ].round(2)

    result["churn_rate_pct"] = (
        100.0 * result["churned_count"] / result["subscribers"]
    ).round(2)

    return result[
        [
            "plan_id",
            "subscribers",
            "avg_charges_inr",
            "churn_rate_pct",
        ]
    ].sort_values("plan_id").reset_index(drop=True)

def pandas_q03(subscribers, plans):
    result = plans[["plan_id", "plan_name"]].merge(
        subscribers.groupby("plan_id").size().rename("subscribers"),
        on="plan_id",
        how="left",
    )

    result["subscribers"] = (
        result["subscribers"].fillna(0).astype(int)
    )

    return result[
        ["plan_id", "plan_name", "subscribers"]
    ].sort_values("plan_id").reset_index(drop=True)

def pandas_q05(tickets):
    billing = set(
        tickets.loc[
            tickets["category"] == "Billing", "subscriber_id"
        ].dropna()
    )

    router = set(
        tickets.loc[
            tickets["category"] == "Router", "subscriber_id"
        ].dropna()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])

def pandas_q07(subscribers):
    result = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    result = result.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
    )

    grouped = result.groupby("city", sort=False)

    result["row_num"] = grouped.cumcount() + 1

    result["rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    result["dense_rnk"] = (
        result.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )

    result["city_avg_charges_inr"] = (
        result.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    result = result[result["row_num"] <= 3]

    return result[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ].reset_index(drop=True)

def pandas_q08(usage):
    data = usage.copy()
    data["month"] = data["month"].astype(str)

    data = data.sort_values(
        ["subscriber_id", "month"]
    )

    grouped = data.groupby("subscriber_id", sort=False)

    data["previous_month_gb"] = grouped["data_gb"].shift(1)

    data["moving_avg_gb"] = (
        data.groupby("subscriber_id")["data_gb"]
        .transform(
            lambda values: values.rolling(
                window=3, min_periods=1
            ).mean()
        )
    )

    october = data[data["month"] == "2026-10"].copy()

    october["usage_change_pct"] = (
        100.0
        * (
            october["data_gb"]
            - october["previous_month_gb"]
        )
        / october["previous_month_gb"].replace(0, np.nan)
    ).round(2)

    october["usage_3m_avg_gb"] = (
        october["moving_avg_gb"].round(2)
    )

    return october[
        [
            "subscriber_id",
            "data_gb",
            "previous_month_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ]
    ].rename(
        columns={
            "data_gb": "usage_oct_gb",
            "previous_month_gb": "usage_sep_gb",
        }
    ).sort_values("subscriber_id").reset_index(drop=True)

# ---------------------------------------------------------
# DuckDB versions of q07 and q08
# ---------------------------------------------------------
def duckdb_q07(subscribers):
    duckdb.register("subscribers_df", subscribers)

    return duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id
                ) AS row_num,
                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,
                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (
                    PARTITION BY city
                ) AS city_avg_charges_inr
            FROM subscribers_df
        )
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            ROUND(city_avg_charges_inr, 2)
                AS city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city, row_num
        """
    ).df()


def duckdb_q08(usage):
    duckdb.register("usage_df", usage)

    return duckdb.sql(
        """
        WITH usage_with_previous AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS previous_month_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS moving_avg_gb
            FROM usage_df
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            previous_month_gb AS usage_sep_gb,
            ROUND(
                100.0 * (data_gb - previous_month_gb)
                / NULLIF(previous_month_gb, 0),
                2
            ) AS usage_change_pct,
            ROUND(moving_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_with_previous
        WHERE month = '2026-10'
        ORDER BY subscriber_id
        """
    ).df()


# ---------------------------------------------------------
# Compare two DataFrames, including numeric tolerance
# ---------------------------------------------------------

def dataframes_match(sql_df, other_df):
    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    left = sql_df.reset_index(drop=True).copy()
    right = other_df.reset_index(drop=True).copy()

    for column in left.columns:
        if (
            pd.api.types.is_numeric_dtype(left[column])
            or pd.api.types.is_numeric_dtype(right[column])
        ):
            left_values = pd.to_numeric(
                left[column], errors="coerce"
            ).to_numpy(dtype=float)

            right_values = pd.to_numeric(
                right[column], errors="coerce"
            ).to_numpy(dtype=float)

            if not np.allclose(
                left_values,
                right_values,
                atol=TOLERANCE,
                rtol=0,
                equal_nan=True,
            ):
                return False
        else:
            left_values = left[column].fillna("").astype(str)
            right_values = right[column].fillna("").astype(str)

            if not left_values.equals(right_values):
                return False

    return True


# ---------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------

def time_function(function):
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    return result, seconds


def time_sql_query(con, sql):
    start = time.perf_counter()
    result = pd.read_sql_query(sql, con)
    seconds = time.perf_counter() - start
    return result, seconds


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    queries = load_named_queries()

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    try:
        subscribers, plans, tickets, usage = load_data(con)

        # Load the SQLite query results created by run_queries.py.
        sql_results = {
            name: pd.read_csv(OUTPUT_DIR / f"sql_{name}.csv")
            for name in [
                "q02_plan_summary",
                "q03_plan_leftjoin",
                "q05_set_operations",
                "q07_top_per_city",
                "q08_usage_trend",
            ]
        }

        # Recompute results with pandas.
        pandas_results = {
            "q02_plan_summary": pandas_q02(subscribers, plans),
            "q03_plan_leftjoin": pandas_q03(subscribers, plans),
            "q05_set_operations": pandas_q05(tickets),
            "q07_top_per_city": pandas_q07(subscribers),
            "q08_usage_trend": pandas_q08(usage),
        }

        # Recompute q07 with DuckDB.
        duckdb_q07_result = duckdb_q07(subscribers)

        reconciliation_rows = []

        for query_name, other_df in pandas_results.items():
            sql_df = sql_results[query_name]

            reconciliation_rows.append({
                "query": query_name,
                "engine": "pandas",
                "rows_sql": len(sql_df),
                "rows_other": len(other_df),
                "match": dataframes_match(sql_df, other_df),
            })

        reconciliation_rows.append({
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_results["q07_top_per_city"]),
            "rows_other": len(duckdb_q07_result),
            "match": dataframes_match(
                sql_results["q07_top_per_city"],
                duckdb_q07_result,
            ),
        })

        pd.DataFrame(reconciliation_rows).to_csv(
            OUTPUT_DIR / "sql_pandas_reconciliation.csv",
            index=False,
        )

        # Run q01 without LIMIT and OFFSET.
        q01_unpaged_sql = re.sub(
            r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$",
            "",
            queries["q01_filter"],
            flags=re.IGNORECASE,
        )

        q01_unpaged = pd.read_sql_query(
            q01_unpaged_sql, con
        )

        (OUTPUT_DIR / "q01_unpaged_rows.txt").write_text(
            str(len(q01_unpaged)),
            encoding="utf-8",
        )

        # Save q09 under the required feature-table filename.
        q09 = pd.read_csv(
            OUTPUT_DIR / "sql_q09_features.csv"
        )
        q09.to_csv(
            OUTPUT_DIR / "subscriber_features.csv",
            index=False,
        )

        # Time q07 and q08 in SQLite, pandas and DuckDB.
        timing_rows = []

        # SQLite timings.
        for name in ["q07_top_per_city", "q08_usage_trend"]:
            _, seconds = time_sql_query(con, queries[name])
            timing_rows.append({
                "engine": "SQLite",
                "query": name,
                "seconds": seconds,
            })

        # Pandas timings.
        pandas_functions = {
            "q07_top_per_city": lambda: pandas_q07(subscribers),
            "q08_usage_trend": lambda: pandas_q08(usage),
        }

        for name, function in pandas_functions.items():
            _, seconds = time_function(function)
            timing_rows.append({
                "engine": "pandas",
                "query": name,
                "seconds": seconds,
            })

        # DuckDB timings.
        duckdb_functions = {
            "q07_top_per_city": lambda: duckdb_q07(subscribers),
            "q08_usage_trend": lambda: duckdb_q08(usage),
        }

        for name, function in duckdb_functions.items():
            _, seconds = time_function(function)
            timing_rows.append({
                "engine": "DuckDB",
                "query": name,
                "seconds": seconds,
            })

        pd.DataFrame(timing_rows).to_csv(
            OUTPUT_DIR / "engine_comparison.csv",
            index=False,
        )

        print("Part B reconciliation completed.")
        print("Created sql_pandas_reconciliation.csv")
        print("Created q01_unpaged_rows.txt")
        print("Created engine_comparison.csv")
        print("Created subscriber_features.csv")

    finally:
        con.close()


if __name__ == "__main__":
    main()
