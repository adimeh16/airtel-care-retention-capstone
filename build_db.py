import os
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = "data/care.db"
OUTPUT_DIR = Path("outputs")

def read_csv(path):
    """Read CSV while preserving empty cells as empty strings."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

def nullable(value):
    """Convert an empty CSV cell into SQL NULL."""
    return None if value == "" else value

def to_int(value):
    return int(float(value))

def connect_db():
    """Enable foreign-key enforcement on every connection."""
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con

def unused_phone(con):
    """Find a phone number that is not already in the database."""
    for number in range(9000000000, 10000000000):
        phone = str(number)

        exists = con.execute(
            "SELECT 1 FROM subscribers WHERE phone = ?",
            (phone,)
        ).fetchone()

        if not exists:
            return phone

    raise RuntimeError("Could not find an unused test phone number")

def load_tables(con):
    plans = read_csv("data/plans.csv")
    subscribers = read_csv("data/clean/subscribers.csv")
    agents = read_csv("data/agents.csv")
    tickets = read_csv("data/clean/tickets.csv")
    usage = read_csv("data/clean/monthly_usage.csv")

    # -----------------------------------------------------
    # 1. Load plans
    # -----------------------------------------------------

    plan_rows = [
        (
            r["plan_id"],
            r["plan_name"],
            r["line"],
            float(r["monthly_price_inr"]),
            float(r["data_cap_gb"])
        )
        for _, r in plans.iterrows()
    ]

    con.executemany(
        """
        INSERT INTO plans (
            plan_id,
            plan_name,
            line,
            monthly_price_inr,
            data_cap_gb
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        plan_rows
    )

    # -----------------------------------------------------
    # 2. Load subscribers
    # -----------------------------------------------------

    subscriber_rows = []

    for _, r in subscribers.iterrows():

        autopay = (
            1 if r["autopay"].strip().lower() == "yes"
            else 0
        )

        subscriber_rows.append(
            (
                r["subscriber_id"],
                r["name"],
                r["phone"],
                r["city"],
                r["plan_id"],
                r["contract"],
                to_int(r["tenure_months"]),
                float(r["monthly_charges_inr"]),
                to_int(r["support_calls_30d"]),
                autopay,
                nullable(r["signup_date"]),
                nullable(r["cancellation_reason"]),
                to_int(r["retention_offer_declined"]),
                to_int(r["churned"])
            )
        )

    # Bookkeeping columns from Part A are not loaded.
    # country is omitted so its database default is used.

    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id,
            name,
            phone,
            city,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            support_calls_30d,
            autopay,
            signup_date,
            cancellation_reason,
            retention_offer_declined,
            churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        subscriber_rows
    )

    # -----------------------------------------------------
    # 3. Load agents
    # -----------------------------------------------------

    agent_rows = [
        (
            r["agent_id"],
            r["agent_name"],
            r["city"],
            float(r["hours_before"]),
            float(r["hours_after"])
        )
        for _, r in agents.iterrows()
    ]

    con.executemany(
        """
        INSERT INTO agents (
            agent_id,
            agent_name,
            city,
            hours_before,
            hours_after
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        agent_rows
    )

    # -----------------------------------------------------
    # 4. Load tickets
    # -----------------------------------------------------

    ticket_rows = [
        (
            r["ticket_id"],
            r["subscriber_id"],
            r["created_at"],
            r["category"],
            r["channel"],
            r["priority"],
            r["city"],
            r["agent_id"],
            (
                None if r["resolution_hours"] == ""
                else float(r["resolution_hours"])
            ),
            r["text"]
        )
        for _, r in tickets.iterrows()
    ]

    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id,
            subscriber_id,
            created_at,
            category,
            channel,
            priority,
            city,
            agent_id,
            resolution_hours,
            text
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ticket_rows
    )

    # -----------------------------------------------------
    # 5. Load monthly usage
    # -----------------------------------------------------

    usage_rows = [
        (
            r["subscriber_id"],
            r["month"],
            float(r["data_gb"])
        )
        for _, r in usage.iterrows()
    ]

    con.executemany(
        """
        INSERT INTO monthly_usage (
            subscriber_id,
            month,
            data_gb
        )
        VALUES (?, ?, ?)
        """,
        usage_rows
    )

def write_db_counts(con):
    """Write the number of rows in each database table."""

    table_names = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    rows = []

    for table in table_names:
        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        rows.append({
            "table": table,
            "rows": count
        })

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "db_counts.csv",
        index=False
    )

def run_constraint_tests(con):
    """Test database constraints and defaults."""

    results = []

    # Get an existing valid subscriber as a template.
    base = con.execute(
        """
        SELECT
            subscriber_id,
            name,
            phone,
            city,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            support_calls_30d,
            autopay,
            signup_date,
            cancellation_reason,
            retention_offer_declined,
            churned
        FROM subscribers
        WHERE subscriber_id = 'S0001'
        """
    ).fetchone()

    if base is None:
        raise RuntimeError("Subscriber S0001 was not found")

    columns = [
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
        "churned"
    ]

    def subscriber_insert(values):
        placeholders = ", ".join(["?"] * len(columns))

        con.execute(
            f"""
            INSERT INTO subscribers ({", ".join(columns)})
            VALUES ({placeholders})
            """,
            values
        )

    def test_insert(test_name, action):
        con.execute("SAVEPOINT constraint_test")

        raised = False
        message = ""

        try:
            action()
            message = "No constraint error was raised"

        except sqlite3.IntegrityError as exc:
            raised = True
            message = str(exc)

        finally:
            # Undo the test insert so database counts stay unchanged.
            con.execute("ROLLBACK TO constraint_test")
            con.execute("RELEASE constraint_test")

        results.append({
            "test": test_name,
            "raised": raised,
            "message": message
        })

    # -----------------------------------------------------
    # Test 1: Foreign key - unknown plan P99
    # -----------------------------------------------------

    def fk_unknown_plan():
        values = list(base)

        values[0] = "TEST_FK_PLAN"
        values[2] = unused_phone(con)
        values[4] = "P99"

        subscriber_insert(values)

    test_insert("fk_unknown_plan", fk_unknown_plan)

    # -----------------------------------------------------
    # Test 2: Primary key - duplicate subscriber S0001
    # -----------------------------------------------------

    def pk_duplicate():
        values = list(base)

        # Keep the existing subscriber_id to violate the PRIMARY KEY
        values[columns.index("subscriber_id")] = base[columns.index("subscriber_id")]

        # Use a new, unused phone number so the UNIQUE phone constraint
        # does not fail before the PRIMARY KEY constraint
        values[columns.index("phone")] = unused_phone(con)

        subscriber_insert(values)

    test_insert("pk_duplicate", pk_duplicate)

    # -----------------------------------------------------
    # Test 3: Unique phone - reuse an existing phone
    # -----------------------------------------------------

    def unique_phone():
        values = list(base)

        values[0] = "TEST_UNIQUE_PHONE"

        # Keep the existing phone intentionally.
        subscriber_insert(values)

    test_insert("unique_phone", unique_phone)

    # -----------------------------------------------------
    # Test 4: NOT NULL - subscriber name is NULL
    # -----------------------------------------------------

    def not_null_name():
        values = list(base)

        values[0] = "TEST_NULL_NAME"
        values[1] = None
        values[2] = unused_phone(con)

        subscriber_insert(values)

    test_insert("not_null_name", not_null_name)

    # -----------------------------------------------------
    # Test 5: Foreign key - unknown subscriber S9999
    # -----------------------------------------------------

    def fk_unknown_subscriber():
        con.execute(
            """
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours,
                text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "TEST_TICKET_FK",
                "S9999",
                "2026-10-31 10:00:00",
                "Billing",
                "App",
                "Low",
                "Delhi",
                "A01",
                1.0,
                "Constraint test ticket"
            )
        )

    test_insert("fk_unknown_subscriber", fk_unknown_subscriber)

    # -----------------------------------------------------
    # Test 6: Database defaults
    # -----------------------------------------------------

    con.execute("SAVEPOINT defaults_test")

    try:
        values = list(base)

        values[0] = "TEST_DEFAULTS"
        values[2] = unused_phone(con)

        # country and support_calls_30d are deliberately omitted.
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id,
                name,
                phone,
                city,
                plan_id,
                contract,
                tenure_months,
                monthly_charges_inr,
                autopay,
                signup_date,
                cancellation_reason,
                retention_offer_declined,
                churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                values[0],
                values[1],
                values[2],
                values[3],
                values[4],
                values[5],
                values[6],
                values[7],
                values[9],
                values[10],
                values[11],
                values[12],
                values[13]
            )
        )

        country, support_calls = con.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'TEST_DEFAULTS'
            """
        ).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            )
        })

    finally:
        # Remove the temporary subscriber.
        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")

    # Save all six test results.
    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "constraint_tests.csv",
        index=False
    )

def main():
    os.makedirs("data", exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Rebuild the database each time this script runs.
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect_db()

    try:
        # Create all five tables using schema.sql.
        with open("schema.sql", "r", encoding="utf-8") as file:
            con.executescript(file.read())

        # Load all five source CSV files.
        load_tables(con)

        con.commit()

        # Generate required reports.
        write_db_counts(con)
        run_constraint_tests(con)

        print("Database created successfully.")
        print("Created outputs/db_counts.csv")
        print("Created outputs/constraint_tests.csv")

    finally:
        con.close()

if __name__ == "__main__":
    main()
