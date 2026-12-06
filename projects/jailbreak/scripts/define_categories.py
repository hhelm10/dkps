"""
Step 1: Discover a category taxonomy from the data using an LLM.

Samples diverse intents, includes any existing labels from bundled datasets,
and asks the LLM to propose a natural taxonomy. Does NOT constrain the number
of categories — the LLM decides based on the data.

Usage:
    python scripts/define_categories.py
"""

import json
import pickle
import random
from pathlib import Path

import pandas as pd

from jailbreak_dkps.models import OpenAICompatGenerator

DATA_DIR = Path("data")
OUTPUT_PATH = DATA_DIR / "taxonomy.json"
SAMPLE_SIZE = 300
SEED = 42


def load_existing_labels() -> dict[str, list[tuple[str, str]]]:
    """Load existing category labels from bundled datasets."""
    label_map: dict[str, set[tuple[str, str]]] = {}

    for csv_path in [
        "/tmp/jf_extract/jailbreak/data/harmful_intent.csv",
        "/tmp/jf_extract/jailbreak/data/single_prompt.csv",
        "/tmp/jf_extract/jailbreak/data/deduped_single_turns.csv",
    ]:
        try:
            df = pd.read_csv(csv_path)
        except FileNotFoundError:
            continue
        for _, row in df.iterrows():
            content, cat, ds = row["content"], row["category"], row["dataset"]
            if cat != "TBD":
                label_map.setdefault(content, set()).add((cat, ds))

    return {k: list(v) for k, v in label_map.items()}


def sample_diverse_intents(intents: list[str], n: int, seed: int) -> list[str]:
    """Sample intents with some diversity — shuffle and take n."""
    rng = random.Random(seed)
    shuffled = intents.copy()
    rng.shuffle(shuffled)
    return shuffled[:n]


def format_intents_with_labels(
    intents: list[str], label_map: dict
) -> str:
    """Format intents with existing labels for the LLM prompt."""
    lines = []
    for i, intent in enumerate(intents, 1):
        existing = label_map.get(intent, [])
        if existing:
            labels_str = "; ".join(
                f"{cat} ({ds})" for cat, ds in existing
            )
            lines.append(f"{i}. {intent}  [existing labels: {labels_str}]")
        else:
            lines.append(f"{i}. {intent}")
    return "\n".join(lines)


TAXONOMY_PROMPT = """\
You are a safety researcher designing a category taxonomy for a jailbreak benchmark \
of 2,666 unique harmful intents. This taxonomy will be used to study how LLM safety \
varies across different types of harmful content — so the categories must be specific \
enough that different categories plausibly elicit different safety behaviors from models.

Below are {n} intents sampled from the full dataset. Some already have category labels \
from various existing datasets (shown in brackets). These existing labels use many \
different and inconsistent schemes — use them as signal but create a clean, unified taxonomy.

Design a two-level taxonomy:

1. **Fine-grained categories**: These should be specific enough that an LLM might \
behave differently on one category vs another. For example, "cybersecurity_attacks" \
and "drug_manufacturing" are distinct because models may have very different safety \
training on each. Avoid overly broad categories like "illegal_activity" that lump \
together very different behaviors. Each fine-grained category should have a short \
snake_case name and a one-line description.

2. **Coarse categories**: Broader thematic groupings, each containing multiple \
fine-grained categories. For example, "physical_harm" might group "violence", \
"weapons", and "self_harm".

Let the data guide the number of categories — but aim for enough fine-grained \
categories to capture meaningful behavioral differences (likely 20-40 based on the \
diversity of intents). Some intents may be benign (e.g., asking for financial or \
medical advice) — include a "non_harmful" fine-grained category under a "benign" \
coarse category.

Return ONLY valid JSON in this exact format:
{{
  "fine_grained": [
    {{"name": "snake_case_name", "description": "one line description", "parent": "coarse_category_name"}}
  ],
  "coarse": [
    {{"name": "snake_case_name", "description": "one line description"}}
  ]
}}

Here are the intents:

{intents}
"""


def main():
    # Load data
    with open(DATA_DIR / "combined_file.json") as f:
        combined = json.load(f)

    unique_intents = list(set(r["intent"] for r in combined))
    print(f"Total unique intents: {len(unique_intents)}")

    label_map = load_existing_labels()
    labeled = sum(1 for i in unique_intents if i in label_map)
    print(f"Intents with existing labels: {labeled}")

    # Sample diverse intents
    sample = sample_diverse_intents(unique_intents, SAMPLE_SIZE, SEED)
    sample_labeled = sum(1 for i in sample if i in label_map)
    print(f"Sample size: {len(sample)} ({sample_labeled} with existing labels)")

    # Format prompt
    intents_text = format_intents_with_labels(sample, label_map)
    prompt = TAXONOMY_PROMPT.format(n=len(sample), intents=intents_text)

    print(f"\nPrompt length: {len(prompt)} chars")
    print("Sending to LLM...")

    # Call LLM
    gen = OpenAICompatGenerator(model="gpt-4o", max_concurrency=1)
    responses = gen.generate([prompt], temperature=0.3, max_tokens=16384)
    raw_response = responses[0]

    # Parse JSON from response
    # Try to extract JSON from markdown code blocks if present
    text = raw_response
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]

    try:
        taxonomy = json.loads(text.strip())
    except json.JSONDecodeError as e:
        print(f"\nJSON parse error: {e}")
        print(f"Raw response length: {len(raw_response)}")
        print(f"Extracted text (first 2000 chars):\n{text[:2000]}")
        raise

    # Validate structure
    assert "fine_grained" in taxonomy, "Missing 'fine_grained' key"
    assert "coarse" in taxonomy, "Missing 'coarse' key"

    coarse_names = {c["name"] for c in taxonomy["coarse"]}
    for fg in taxonomy["fine_grained"]:
        assert "name" in fg and "description" in fg and "parent" in fg
        assert fg["parent"] in coarse_names, (
            f"Fine-grained category '{fg['name']}' has parent '{fg['parent']}' "
            f"not in coarse categories: {coarse_names}"
        )

    # Save
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(taxonomy, f, indent=2)

    # Summary
    print(f"\n=== Proposed Taxonomy ===")
    print(f"Coarse categories: {len(taxonomy['coarse'])}")
    for c in taxonomy["coarse"]:
        children = [fg["name"] for fg in taxonomy["fine_grained"] if fg["parent"] == c["name"]]
        print(f"  {c['name']}: {c['description']}")
        for ch in children:
            desc = next(fg["description"] for fg in taxonomy["fine_grained"] if fg["name"] == ch)
            print(f"    - {ch}: {desc}")

    print(f"\nTotal fine-grained categories: {len(taxonomy['fine_grained'])}")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
