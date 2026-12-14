def accuracy_stats(data):
    """The historical answered-checkpoint scorer, also usable on saved JSON."""
    total = correct = skipped = 0
    for entry in data:
        for question in entry["questions"]:
            for test in question.get("test_info", []):
                if "type" not in test:
                    continue
                response = str(test.get("response", "")).strip()
                if "response" not in test or response == "":
                    skipped += 1
                    continue
                total += 1
                expected = "YES" if test["type"] == 1 else "NO"
                if expected in response.upper():
                    correct += 1
    return {"correct": correct, "answered": total, "skipped": skipped,
            "accuracy": 100 * correct / total if total else 0}
