import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean"
OUTPUTS = ROOT / "outputs"

URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2,
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}

def main():
    # Load accepted extraction results.
    extraction = pd.read_csv(
        OUTPUTS / "extraction_results.csv",
        dtype=str,
        keep_default_na=False,
    )

    extraction = extraction[extraction["status"] == "accepted"].copy()

    # Load clean ticket dates and subscriber information.
    tickets = pd.read_csv(DATA / "tickets.csv")
    features = pd.read_csv(OUTPUTS / "subscriber_features.csv")
    scores = pd.read_csv(OUTPUTS / "churn_scores.csv")

    # Keep the columns needed to join the records.
    tickets = tickets[["ticket_id", "subscriber_id", "created_at"]]

    features = features[["subscriber_id", "churned"]]

    scores = scores[["subscriber_id", "risk_band", "churn_probability"]]

    # Attach ticket details.
    queue = extraction.merge(
        tickets,
        on="ticket_id",
        how="inner",
        validate="one_to_one",
    )

    queue = queue.merge(
        features,
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    queue = queue.merge(
        scores,
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    if queue[["created_at", "risk_band", "churn_probability", "churned"]].isna().any().any():
        raise ValueError("Missing ticket dates, churn labels, or churn scores.")

    # Build urgency-only queue.
    queue["urgency_order"] = (
        queue["urgency"].str.lower().map(URGENCY_ORDER)
    )

    if queue["urgency_order"].isna().any():
        raise ValueError("Unexpected urgency value in extraction results.")

    urgency_only = queue.sort_values(
        ["urgency_order", "created_at", "ticket_id"],
        kind="stable",
    ).head(25).copy()

    # Build risk-aware queue.
    queue["risk_order"] = queue["risk_band"].map(RISK_ORDER)

    if queue["risk_order"].isna().any():
        raise ValueError("Unexpected risk band in churn scores.")

    risk_aware = queue.sort_values(
        ["urgency_order", "risk_order", "created_at", "ticket_id"],
        kind="stable",
    ).head(25).copy()

    # Save the risk-aware queue.
    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_aware[output_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False,
    )

    # Calculate distinct-subscriber churn rates.
    base_churn_rate = features["churned"].mean()

    urgency_subscribers = urgency_only.drop_duplicates("subscriber_id")
    risk_subscribers = risk_aware.drop_duplicates("subscriber_id")

    urgency_churn_rate = urgency_subscribers["churned"].mean()
    risk_churn_rate = risk_subscribers["churned"].mean()

    risk_lift = (
        risk_churn_rate / base_churn_rate
        if base_churn_rate > 0
        else None
    )

    low_band_tickets = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": round(float(base_churn_rate), 4),
        "urgency_only_distinct_subscribers": int(
            urgency_subscribers["subscriber_id"].nunique()
        ),
        "urgency_only_churn_rate": round(float(urgency_churn_rate), 4),
        "risk_aware_distinct_subscribers": int(
            risk_subscribers["subscriber_id"].nunique()
        ),
        "risk_aware_churn_rate": round(float(risk_churn_rate), 4),
        "risk_aware_lift": round(float(risk_lift), 2) if risk_lift is not None else None,
        "urgency_only_low_band_tickets": low_band_tickets,
    }

    with open(OUTPUTS / "queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=4)

    print("=" * 55)
    print("PART E5 - PRIORITY QUEUE")
    print("=" * 55)
    print("\nRisk-aware queue:")
    print(risk_aware[output_columns].to_string(index=False))
    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))
    print("\nPart E5 completed.")


if __name__ == "__main__":
    main()
