import os
import time
import json
import requests

from mock_api import MockTicketAPI

def fetch_all(api, per_page=50, sleep=time.sleep):

    # Read the API token and prepare the request header
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    # Store all tickets fetched from the API
    rows = []

    # Store ingestion statistics
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    # Start fetching from page 1
    page = 1

    # Track consecutive failures for the current page
    failure_count = 0

    while True:

        try:
            # Count every API attempt, including attempts that time out
            stats["api_calls"] += 1

            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers
            )

        except requests.exceptions.Timeout:

            stats["timeouts"] += 1
            failure_count += 1

            # Stop after 5 consecutive failures
            if failure_count >= 5:
                raise RuntimeError(
                    f"Page {page} failed 5 consecutive times"
                )

            # Exponential backoff: 1, 2, 4, 8 seconds...
            wait_seconds = 2 ** (failure_count - 1)

            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds

            # Retry the same page
            continue

        # Handle HTTP 429: Too Many Requests
        if response.status_code == 429:

            stats["rate_limited_429"] += 1
            failure_count += 1

            if failure_count >= 5:
                raise RuntimeError(
                    f"Page {page} failed 5 consecutive times"
                )

            # Use Retry-After when provided
            retry_after = response.headers.get("Retry-After")

            if retry_after is not None:
                wait_seconds = float(retry_after)
            else:
                # Otherwise use exponential backoff
                wait_seconds = 2 ** (failure_count - 1)

            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds

            # Retry the same page
            continue

        # Do not retry HTTP 400 or 401
        if response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status code "
                f"{response.status_code}"
            )

        # Handle a successful response
        if response.status_code == 200:

            # A successful request resets consecutive failures
            failure_count = 0

            page_rows = response.json()

            # An empty page means there are no more tickets
            if not page_rows:
                break

            # Add the tickets from this page to the main list
            rows.extend(page_rows)

            stats["raw_rows_fetched"] += len(page_rows)
            stats["pages_with_data"] += 1

            # Move to the next page
            page += 1

        else:
            raise RuntimeError(
                f"Unexpected API status code: {response.status_code}"
            )

    # Remove duplicate ticket IDs while keeping the first occurrence
    unique_rows = []
    seen_ticket_ids = set()

    for ticket in rows:

        ticket_id = ticket["ticket_id"]

        if ticket_id not in seen_ticket_ids:
            seen_ticket_ids.add(ticket_id)
            unique_rows.append(ticket)

    # Update final ticket counts
    stats["unique_tickets"] = len(unique_rows)

    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def main():

    # Create the mock API
    api = MockTicketAPI()

    # Fetch all tickets.
    # The lambda prevents actual waiting during this batch run.
    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    # Create the outputs folder if it does not exist
    os.makedirs("outputs", exist_ok=True)

    # Test authentication separately using a fresh API instance
    auth_api = MockTicketAPI()

    auth_failure_status = None
    auth_failure_retried = False

    try:
        # Intentionally make a request without an Authorization header
        auth_response = auth_api.get(
            page=1,
            per_page=50
        )

        auth_failure_status = auth_response.status_code

    except requests.exceptions.Timeout:
        # This mock authentication check is not expected to time out
        auth_failure_status = None

    # Add authentication test results to the report
    stats["auth_failure_status"] = auth_failure_status
    stats["auth_failure_retried"] = auth_failure_retried

    # Write the ingestion report
    report_path = "outputs/ingest_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=4)

    print("Ticket ingestion completed.")
    print(f"Raw tickets fetched: {stats['raw_rows_fetched']}")
    print(f"Unique tickets: {stats['unique_tickets']}")
    print(f"Duplicates removed: {stats['duplicates_removed']}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()