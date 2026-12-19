import json
from pathlib import Path

import pandas as pd

# Import the prompt-building and validation functions from contract.py.
from contract import build_prompt, clean_for_prompt, parse, check

# Import the provided mock LLM extraction function.
from mock_llm import mock_extract

# Define the input and output file paths used in Part E1.
INPUT_FILE = Path("data/clean/tickets.csv")
OUTPUT_DIR = Path("outputs")

def load_sample():
    """
    Load the cleaned ticket data and select the first 300 tickets
    for the extraction experiment.
    """

    # Read all columns as strings to preserve IDs and avoid unwanted NA conversions.
    tickets = pd.read_csv(
        INPUT_FILE,
        dtype=str,
        keep_default_na=False
    )

    # Sort tickets to make the sample reproducible.
    tickets = tickets.sort_values("ticket_id").head(300).copy()

    # Clean ticket text before passing it to the mock LLM.
    tickets["clean_text"] = tickets["text"].apply(clean_for_prompt)

    return tickets


def extract_one(ticket_id, text, max_attempts):
    """
    Extract structured information from one ticket.
    Counts every prompt sent, including retry prompts.
    """
    feedback = ""
    prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)

        # Count the exact prompt sent to the model.
        prompt_chars += len(prompt)

        raw_response = mock_extract(prompt, ticket_id, attempt)

        # First, parse the response as strict JSON.
        try:
            result = parse(raw_response)
        except (ValueError, TypeError):
            last_failure = "parse"
            feedback = (
                "Your previous response was invalid: "
                "the response was not valid JSON. "
                "Return a valid JSON object."
            )
            continue

        # Next, validate the parsed JSON against the contract.
        problems = check(result)

        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "issue_type": result["issue_type"],
                "urgency": result["urgency"],
                "result": result,
                "prompt_chars": prompt_chars
            }

        last_failure = "; ".join(problems)
        feedback = (
            "Your previous response was invalid: "
            + last_failure
        )

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "result": None,
        "prompt_chars": prompt_chars
    }

def run_extraction(tickets, max_attempts):
    results = []

    for _, ticket in tickets.iterrows():
        result = extract_one(
            ticket["ticket_id"],
            ticket["clean_text"],
            max_attempts
        )
        results.append(result)

    return results

def run_tradeoff(tickets):
    tradeoff_rows = []

    for max_attempts in [1, 2, 3]:
        results = run_extraction(tickets, max_attempts)

        accepted = sum(
            row["status"] == "accepted" for row in results
        )
        rejected = sum(
            row["status"] == "rejected" for row in results
        )
        total_attempts = sum(row["attempts"] for row in results)
        total_prompt_chars = sum(
            row["prompt_chars"] for row in results
        )

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": total_attempts / len(tickets),
            "prompt_chars": total_prompt_chars
        })

    pd.DataFrame(tradeoff_rows).to_csv(
        "outputs/extraction_tradeoff.csv",
        index=False
    )

def save_selected_results(tickets):
    """
    Run extraction using two attempts and save the selected results.
    """

    # Use two attempts as the selected retry configuration.
    results = run_extraction(tickets, max_attempts=2)

    # Save the key output fields required for reporting.
    output_df = pd.DataFrame([
        {
            "ticket_id": result["ticket_id"],
            "status": result["status"],
            "attempts": result["attempts"],
            "failure_reason": result["failure_reason"],
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
        }
        for result in results
    ])

    output_df.to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False
    )

    return results

def save_prompt_cleaning_metrics(tickets):
    """
    Measure prompt cleaning against the original ticket text.
    """

    # Load the original, unnormalized ticket text.
    with open("data/ticket_store.json", "r", encoding="utf-8") as file:
        raw_tickets = json.load(file)

    # Select the same first 300 tickets in ticket_id order.
    raw_tickets = sorted(
        raw_tickets,
        key=lambda ticket: ticket["ticket_id"]
    )[:300]

    chars_before = sum(
        len(ticket["text"]) for ticket in raw_tickets
    )

    # Count the actual cleaned text used for extraction.
    chars_after = tickets["clean_text"].str.len().sum()

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before > 0
        else 0
    )

    metrics = {
        "chars_before": int(chars_before),
        "chars_after": int(chars_after),
        "reduction_pct": round(reduction_pct, 2),
    }

    with open(
        OUTPUT_DIR / "prompt_cleaning.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=2)

def save_quality_metrics(results, tickets):
    """
    Compare extracted issue_type against the expected issue_type
    derived from each ticket's original category.
    """

    category_mapping = {
        "billing": "billing",
        "router": "technical",
        "sim": "technical",
        "roaming": "technical",
        "cancellation": "cancellation",
        "other": "other"
    }

    # Map ticket IDs to their expected issue types.
    expected_types = {}

    for _, ticket in tickets.iterrows():
        category = ticket["category"].strip().lower()
        expected_types[ticket["ticket_id"]] = (
            category_mapping.get(category)
        )

    accepted_results = [
        row for row in results
        if row["status"] == "accepted"
    ]

    correct = 0

    for row in accepted_results:
        expected = expected_types.get(row["ticket_id"])

        if row["issue_type"] == expected:
            correct += 1

    agreement = (
        correct / len(accepted_results)
        if accepted_results else 0
    )

    quality = {
        "accepted": len(accepted_results),
        "issue_type_agreement": round(agreement, 4)
    }

    with open("outputs/extraction_quality.json", "w") as file:
        json.dump(quality, file, indent=4)

def main():
    """
    Execute all Part E1 extraction experiments and save the outputs.
    """

    # Create the outputs folder if it does not already exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the reproducible 300-ticket sample.
    tickets = load_sample()

    # Compare the impact of different retry limits.
    run_tradeoff(tickets)

    # Run the selected extraction configuration and save results.
    results = save_selected_results(tickets)

    # Measure the impact of prompt cleaning.
    save_prompt_cleaning_metrics(tickets)

    # Evaluate issue-type agreement for accepted extractions.
    save_quality_metrics(results, tickets)

    print("Part E1 extraction completed successfully.")
    print(f"Tickets processed: {len(tickets)}")
    print(f"Accepted: {sum(r['status'] == 'accepted' for r in results)}")
    print(f"Rejected: {sum(r['status'] == 'rejected' for r in results)}")

# Run the main workflow only when this file is executed directly.
if __name__ == "__main__":
    main()
