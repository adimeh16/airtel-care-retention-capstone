import os
import re
from collections import deque

import pandas as pd

# --------------------------------------------------
# E3 - GUARD RAILS
# --------------------------------------------------

def guard(text):
    """Return the first matching guard decision."""

    # Rule 1: empty after trimming
    if text is None or str(text).strip() == "":
        return "empty"

    text = str(text)

    # Rule 2: more than 300 characters as typed
    if len(text) > 300:
        return "too_long"

    lowered = text.lower()

    # Rule 3: blocked prompt-injection phrases
    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous",
    ]

    if any(phrase in lowered for phrase in blocked_phrases):
        return "blocked_keyword"

    # Rule 4: any character repeated 8 or more times consecutively
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    # No guard rule matched
    return "allow"

class RateLimiter:
    """Allow at most max_calls within the rolling time window."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = deque()

    def allow(self, timestamp):
        timestamp = float(timestamp)

        # The window is (timestamp - window_seconds, timestamp].
        # Remove timestamps at or before the excluded lower boundary.
        while (
            self.allowed_timestamps
            and self.allowed_timestamps[0] <= timestamp - self.window_seconds
        ):
            self.allowed_timestamps.popleft()

        if len(self.allowed_timestamps) < self.max_calls:
            self.allowed_timestamps.append(timestamp)
            return True

        # Denied calls are not added to the window.
        return False

def run_guard_tests():
    tests = pd.read_csv(
        "data/guard_tests.csv",
        dtype=str,
        keep_default_na=False
    )

    # The supplied test file uses test_id, text and expected.
    results = []

    for _, row in tests.iterrows():
        test_id = row["test_id"]
        text = row["text"]
        expected = row["expected"].strip()
        got = guard(text)

        results.append({
            "test_id": test_id,
            "expected": expected,
            "got": got,
            "pass": got == expected
        })

    result_df = pd.DataFrame(
        results,
        columns=["test_id", "expected", "got", "pass"]
    )

    os.makedirs("outputs", exist_ok=True)
    result_df.to_csv("outputs/guard_results.csv", index=False)

    print("\nGuard test results:")
    print(result_df.to_string(index=False))
    print(f"\nPassed: {result_df['pass'].sum()}/{len(result_df)}")

def run_rate_limit_tests():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    results = []

    for index, timestamp in enumerate(timestamps):
        allowed = limiter.allow(timestamp)

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    result_df = pd.DataFrame(
        results,
        columns=["index", "timestamp", "allowed"]
    )

    os.makedirs("outputs", exist_ok=True)
    result_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("\nRate-limit results:")
    print(result_df.to_string(index=False))

def main():
    print("=" * 55)
    print("PART E3 - GUARD RAILS")
    print("=" * 55)

    run_guard_tests()
    run_rate_limit_tests()

    print("\nPart E3 completed.")
    print("\nGenerated files:")
    print("outputs/guard_results.csv")
    print("outputs/rate_limit_results.csv")

if __name__ == "__main__":
    main()