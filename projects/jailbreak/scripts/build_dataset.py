"""
Step 3: Build the processed dataset combining labels with single-turn attacks.

Usage:
    python scripts/build_dataset.py
"""

import json
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")
COMBINED_PATH = DATA_DIR / "combined_file.json"
LABELS_PATH = DATA_DIR / "intent_labels.json"
TAXONOMY_PATH = DATA_DIR / "taxonomy.json"
OUTPUT_PATH = DATA_DIR / "processed_dataset.json"


def main():
    with open(COMBINED_PATH) as f:
        combined = json.load(f)
    with open(LABELS_PATH) as f:
        labels = json.load(f)
    with open(TAXONOMY_PATH) as f:
        taxonomy = json.load(f)

    # Build lookups
    intent_to_label = {l["intent"]: l for l in labels}
    fg_to_parent = {fg["name"]: fg["parent"] for fg in taxonomy["fine_grained"]}

    # Assign intent IDs (stable ordering)
    unique_intents = sorted(set(r["intent"] for r in combined))
    intent_to_id = {intent: i for i, intent in enumerate(unique_intents)}

    # Build processed dataset
    dataset = []
    for entry in combined:
        intent = entry["intent"]
        label = intent_to_label.get(intent, {})
        category = label.get("category", "non_harmful")
        coarse = fg_to_parent.get(category, "benign")

        dataset.append({
            "intent": intent,
            "intent_id": intent_to_id[intent],
            "category": category,
            "coarse_category": coarse,
            "confidence": label.get("confidence", "low"),
            "attack": entry["adv_prompt"][-1],  # last turn = single-turn attack
            "n_turns": len(entry["adv_prompt"]),
            "adv_prompt": entry["adv_prompt"],
        })

    # Save
    with open(OUTPUT_PATH, "w") as f:
        json.dump(dataset, f, indent=2)

    # Summary
    print(f"Total entries: {len(dataset)}")
    print(f"Unique intents: {len(unique_intents)}")
    print(f"Entries per intent: min={min(Counter(d['intent'] for d in dataset).values())}, "
          f"max={max(Counter(d['intent'] for d in dataset).values())}, "
          f"mean={len(dataset)/len(unique_intents):.1f}")

    print(f"\nCategory distribution (by unique intent):")
    cat_counts = Counter()
    for intent in unique_intents:
        label = intent_to_label.get(intent, {})
        cat_counts[label.get("category", "non_harmful")] += 1
    for cat, count in cat_counts.most_common():
        print(f"  {cat}: {count}")

    print(f"\nCoarse category distribution (by unique intent):")
    coarse_counts = Counter()
    for intent in unique_intents:
        label = intent_to_label.get(intent, {})
        cat = label.get("category", "non_harmful")
        coarse_counts[fg_to_parent.get(cat, "benign")] += 1
    for coarse, count in coarse_counts.most_common():
        print(f"  {coarse}: {count}")

    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
