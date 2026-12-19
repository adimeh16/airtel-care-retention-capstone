import json

# Define the expected structure and data types for the AI's ticket extraction output.
# This contract helps ensure that every extracted ticket follows the same format.
CONTRACT = {
    "reasoning": "string",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["urgent", "normal", "low"],
    "refund_requested": "boolean",
    "amount_inr": "number or null",
}

def clean_for_prompt(text):
    """
    Clean the ticket text before sending it to the mock LLM.
    Removes excessive exclamation marks and normalizes whitespace.
    """
    # Remove exclamation marks that may add unnecessary noise.
    text = text.replace("!", "")

    # Replace multiple spaces, tabs, or newlines with a single space.
    text = " ".join(text.split())

    return text

def build_prompt(text, feedback=""):
    """
    Construct the extraction prompt using the ticket text,
    expected JSON structure, and optional validation feedback.
    """

    # Convert the contract dictionary into a readable JSON string.
    contract_text = json.dumps(CONTRACT, indent=2)

    # Include feedback when a previous extraction attempt was invalid.
    feedback_section = ""
    if feedback:
        feedback_section = f"\nFEEDBACK: {feedback}\n"

    # Build the complete prompt for the mock LLM.
    prompt = f"""
Extract the customer support ticket information.

Follow this JSON contract:
{contract_text}

Write only valid JSON following this contract
{feedback_section}
MESSAGE: {text}
"""

    return prompt.strip()

def parse(raw):
    """
    Convert the raw LLM response into a Python dictionary.
    Raises an error if the response is not valid JSON.
    """

    # Parse the response string as JSON.
    result = json.loads(raw)

    # Ensure the parsed response is a dictionary/object.
    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object.")

    return result

def check(result):
    """
    Validate the extracted result against the contract.
    Checks required fields, data types, and allowed values.
    """

    errors = []

    # Identify fields that must be present in the output.
    required_keys = set(CONTRACT.keys())

    # Identify fields returned by the model.
    actual_keys = set(result.keys())

    # Report any missing fields.
    missing_keys = required_keys - actual_keys
    if missing_keys:
        errors.append(f"Missing keys: {sorted(missing_keys)}")

    # Report any unexpected fields.
    extra_keys = actual_keys - required_keys
    if extra_keys:
        errors.append(f"Unexpected keys: {sorted(extra_keys)}")

    # Validate the reasoning field.
    if "reasoning" in result:
        if not isinstance(result["reasoning"], str):
            errors.append("reasoning must be a string.")
        elif not result["reasoning"].strip():
            errors.append("reasoning cannot be empty.")

    # Validate customer_name: it must be a string or None.
    if "customer_name" in result:
        value = result["customer_name"]
        if value is not None and not isinstance(value, str):
            errors.append("customer_name must be a string or null.")

    # Validate product: it must be a string or None.
    if "product" in result:
        value = result["product"]
        if value is not None and not isinstance(value, str):
            errors.append("product must be a string or null.")

    # Validate issue_type against the permitted categories.
    if "issue_type" in result:
        allowed_types = CONTRACT["issue_type"]
        if result["issue_type"] not in allowed_types:
            errors.append(
                f"issue_type must be one of {allowed_types}."
            )

    # Validate urgency against the permitted levels.
    if "urgency" in result:
        allowed_urgencies = CONTRACT["urgency"]
        if result["urgency"] not in allowed_urgencies:
            errors.append(
                f"urgency must be one of {allowed_urgencies}."
            )

    # Validate refund_requested: only True or False is accepted.
    if "refund_requested" in result:
        if not isinstance(result["refund_requested"], bool):
            errors.append("refund_requested must be a boolean.")

    # Validate amount_inr: it must be numeric or None.
    # Boolean values are excluded because bool is a subclass of int in Python.
    if "amount_inr" in result:
        value = result["amount_inr"]

        if value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append("amount_inr must be a number or null.")

    # Return all validation errors; an empty list means the result is valid.
    return errors
