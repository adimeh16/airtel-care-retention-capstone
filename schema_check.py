import pandas as pd


SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def safe_int(value):
    """Convert value to int, returning None if conversion fails."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    """Convert value to float, returning None if conversion fails."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Validate a single record dictionary against schema rules and return (field, rule) violations."""
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Treat common null-like strings as missing values
        if value is None or str(value).strip().lower() in ("", "na", "null", "none"):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        # Cast value to the expected type
        field_type = rules["type"]
        if field_type == "int":
            converted = safe_int(value)
        elif field_type == "float":
            converted = safe_float(value)
        else:
            converted = value if isinstance(value, str) else None

        if converted is None:
            violations.append((field, "type"))
            continue

        # Check range and allowed-value constraints
        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))

        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))

        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def validate_stage(df, stage):
    """Validate all rows in a DataFrame for a given pipeline stage and aggregate violation counts."""
    violations = []
    rows_with_violation = 0

    for record in df.to_dict(orient="records"):
        record_violations = validate_record(record, SCHEMA)

        if record_violations:
            rows_with_violation += 1

        for field, rule in record_violations:
            violations.append({
                "stage": stage,
                "field": field,
                "rule": rule
            })

    # Aggregate violation counts by field and rule
    if violations:
        violations_df = pd.DataFrame(violations)
        counts = (
            violations_df
            .groupby(["field", "rule"])
            .size()
            .reset_index(name="violations")
        )
        counts.insert(0, "stage", stage)
        report_rows = counts.to_dict(orient="records")
    else:
        report_rows = []

    # Append summary row for total invalid records in this stage
    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violation
    })

    return report_rows


# Load datasets as raw strings so pandas doesn't auto-parse missing values before validation
raw_df = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

clean_df = pd.read_csv(
    "data/clean/subscribers.csv",
    dtype=str,
    keep_default_na=False
)

# Run validation across stages and export summary report
report = []
report.extend(validate_stage(raw_df, "raw"))
report.extend(validate_stage(clean_df, "clean"))

report_df = pd.DataFrame(
    report,
    columns=["stage", "field", "rule", "violations"]
)
report_df.to_csv("outputs/validation_report.csv", index=False)