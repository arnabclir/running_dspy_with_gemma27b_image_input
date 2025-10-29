# -*- coding: utf-8 -*-
"""
Dataset Loader and Metric for Gemma GEPA Optimization

Adapted from pan_card_gepa.py to work with Gemma's constraints:
- Image URLs as strings (not dspy.Image objects)
- 3-field extraction: name, date_of_birth, id_number
- Field-level exact match metric with feedback for GEPA
"""

import pandas as pd
import dspy
from typing import Tuple, List


def load_gemma_dataset(
    excel_path: str = "PAN_CARD_Datasets.xlsx",
    dev_fraction: float = 0.3,
    min_dev: int = 2,
) -> Tuple[List[dspy.Example], List[dspy.Example]]:
    """
    Load PAN card dataset for Gemma GEPA optimization.

    Args:
        excel_path: Path to Excel file with PAN card data
        dev_fraction: Fraction of data to use for dev set (default 0.3 = 30%)
        min_dev: Minimum number of examples in dev set

    Returns:
        (trainset, devset) tuple of dspy.Example lists
    """
    # Load Excel file
    df = pd.read_excel(excel_path)
    df.columns = df.columns.str.strip()

    # Rename columns to match expected format
    df = df.rename(
        columns={
            "Name": "name",
            "DOB": "date_of_birth",
            "PAN Number": "id_number",
            "url": "image_url",
        }
    )

    # Format date of birth
    df["date_of_birth"] = pd.to_datetime(
        df["date_of_birth"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    # Create dspy.Example objects
    examples = []
    for _, row in df.iterrows():
        # IMPORTANT: image_url is a STRING, not dspy.Image
        # (Gemma accesses images via URL in the prompt text)
        ex = dspy.Example(
            image_url=row["image_url"],  # String!
            name=row["name"].strip(),
            date_of_birth=row["date_of_birth"],
            id_number=row["id_number"].strip(),
        ).with_inputs("image_url")  # Only image_url is input

        examples.append(ex)

    # Split into train and dev sets
    split = max(min_dev, int(len(examples) * dev_fraction))
    split = min(split, len(examples) - 1)  # Ensure at least 1 training example

    trainset = examples[split:]  # Later examples for training
    devset = examples[:split]  # Earlier examples for dev

    print(f"📊 Dataset loaded: {len(trainset)} train, {len(devset)} dev examples")

    return trainset, devset


# =============================================================================
# Metric Function with Feedback for GEPA
# =============================================================================


def _match(pred: str, gold: str) -> bool:
    """Check if predicted value matches gold value (case-insensitive, trimmed)."""
    pred_clean = (pred or "").strip().lower()
    gold_clean = (gold or "").strip().lower()
    return pred_clean == gold_clean


def metric_with_feedback(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace=None,
    pred_name=None,
    pred_trace=None,
) -> dspy.Prediction:
    """
    Metric function for GEPA optimization.

    Computes field-level exact match accuracy and provides detailed feedback
    for GEPA to use during reflection.

    Args:
        gold: Ground truth dspy.Example with gold labels
        pred: Predicted dspy.Prediction from the model
        trace: (optional) execution trace (ignored)
        pred_name: (optional) predictor name (ignored)
        pred_trace: (optional) predictor trace (ignored)

    Returns:
        dspy.Prediction with score (float 0-1) and feedback (string)
    """

    # Check each field
    ok_name = _match(pred.name, gold.name)
    ok_dob = _match(pred.date_of_birth, gold.date_of_birth)
    ok_id = _match(pred.id_number, gold.id_number)

    # Compute score (average of correct fields)
    score = (ok_name + ok_dob + ok_id) / 3.0

    # Build feedback for fields that failed
    feedback_parts = []

    if not ok_name:
        feedback_parts.append(
            f"Wrong name → predicted '{pred.name}', expected '{gold.name}'"
        )

    if not ok_dob:
        feedback_parts.append(
            f"Wrong date_of_birth → predicted '{pred.date_of_birth}', expected '{gold.date_of_birth}'"
        )

    if not ok_id:
        feedback_parts.append(
            f"Wrong id_number → predicted '{pred.id_number}', expected '{gold.id_number}'"
        )

    # Combine feedback
    feedback = " | ".join(feedback_parts) if feedback_parts else "All fields correct!"

    # Return as dspy.Prediction (GEPA requires this format)
    return dspy.Prediction(score=score, feedback=feedback)


# =============================================================================
# Testing
# =============================================================================


def test_dataset_loading():
    """Test that dataset loading works correctly."""
    print("=" * 70)
    print("Testing Dataset Loading for Gemma GEPA")
    print("=" * 70)

    try:
        trainset, devset = load_gemma_dataset()

        print("\n✅ Dataset loaded successfully!")
        print(f"  Train examples: {len(trainset)}")
        print(f"  Dev examples: {len(devset)}")

        if len(devset) > 0:
            print("\n📋 Sample dev example:")
            ex = devset[0]
            print(f"  Image URL: {ex.image_url}")
            print(f"  Name: {ex.name}")
            print(f"  DOB: {ex.date_of_birth}")
            print(f"  ID: {ex.id_number}")
            print(f"  Input fields: {ex.inputs()}")

        if len(trainset) > 0:
            print("\n📋 Sample train example:")
            ex = trainset[0]
            print(f"  Image URL: {ex.image_url}")
            print(f"  Name: {ex.name}")
            print(f"  DOB: {ex.date_of_birth}")
            print(f"  ID: {ex.id_number}")

        return True

    except Exception as e:
        print(f"\n❌ FAILED: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_metric_function():
    """Test that metric function works correctly."""
    print("\n" + "=" * 70)
    print("Testing Metric Function")
    print("=" * 70)

    # Create test example and prediction
    example = dspy.Example(
        image_url="https://example.com/pan.jpg",
        name="JOHN DOE",
        date_of_birth="1990-01-15",
        id_number="ABCDE1234F",
    )

    # Test 1: Perfect match
    pred_perfect = dspy.Prediction(
        name="JOHN DOE", date_of_birth="1990-01-15", id_number="ABCDE1234F"
    )

    result = metric_with_feedback(example, pred_perfect)
    print(f"\n✅ Perfect match test:")
    print(f"  Score: {result.score}")
    print(f"  Feedback: {result.feedback}")
    assert result.score == 1.0, "Perfect match should score 1.0"

    # Test 2: Partial match
    pred_partial = dspy.Prediction(
        name="JOHN DOE",
        date_of_birth="1990-01-15",
        id_number="WRONG1234F",  # Wrong ID
    )

    result2 = metric_with_feedback(example, pred_partial)
    print(f"\n⚠️  Partial match test:")
    print(f"  Score: {result2.score}")
    print(f"  Feedback: {result2.feedback}")
    assert result2.score == 2.0 / 3.0, "2/3 correct should score 0.666..."

    # Test 3: No match
    pred_none = dspy.Prediction(
        name="WRONG NAME", date_of_birth="2000-12-31", id_number="WRONG1234F"
    )

    result3 = metric_with_feedback(example, pred_none)
    print(f"\n❌ No match test:")
    print(f"  Score: {result3.score}")
    print(f"  Feedback: {result3.feedback}")
    assert result3.score == 0.0, "No match should score 0.0"

    print("\n✅ All metric tests passed!")
    return True


if __name__ == "__main__":
    # Test dataset loading
    success1 = test_dataset_loading()

    # Test metric function
    success2 = test_metric_function()

    if success1 and success2:
        print("\n" + "=" * 70)
        print("🎉 Dataset and Metric Ready for GEPA!")
        print("=" * 70)
