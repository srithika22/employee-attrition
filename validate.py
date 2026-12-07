import json

with open("metrics.json") as f:
    metrics = json.load(f)

assert metrics["accuracy"] >= 0.60
assert metrics["f1"] >= 0.25
assert metrics["recall"] >= 0.50

print("Model performance validation passed")
