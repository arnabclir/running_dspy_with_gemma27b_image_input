"""
gepa_pan_card.py
End-to-end GEPA optimisation for PAN-card information extraction
----------------------------------------------------------------
1.  Baseline:   reuse `DocumentInfoExtractor` from pan_card_dspy_simple.py
2.  Data:       load gold labels via pan_card_example.py (produces train & dev sets)
3.  Metric:     strict field-level exact-match accuracy with feedback text
4.  GEPA:       reflect on feedback to improve the extractor’s prompt
"""

import pandas as pd
import dspy

# ------------------------------------------------------------------
# 1. Re-use your simple extractor
# ------------------------------------------------------------------
from pan_card_dspy_simple import DocumentInfoExtractor  # noqa

# ------------------------------------------------------------------
# 2. Dataset helper (from pan_card_example.py, shortened)
# ------------------------------------------------------------------
def load_dataset(excel_path="PAN_CARD_Datasets.xlsx", dev_fraction=0.3, min_dev=2):
    df = pd.read_excel(excel_path)
    df.columns = df.columns.str.strip()

    df = df.rename(
        columns={
            "Name": "name",
            "DOB": "date_of_birth",
            "PAN Number": "id_number",
            "url": "image_url",
        }
    )

    df["father_name"] = ""  # gold file has no father’s name
    df["date_of_birth"] = (
        pd.to_datetime(df["date_of_birth"], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    examples = []
    for _, row in df.iterrows():
        ex = dspy.Example(
            image_url=dspy.Image.from_url(row["image_url"]),
            name=row["name"].strip(),
            father_name=row["father_name"],
            date_of_birth=row["date_of_birth"],
            id_number=row["id_number"].strip(),
        ).with_inputs("image_url")
        examples.append(ex)

    # configurable dev split: use a fraction but ensure a minimum dev set size
    split = max(min_dev, int(len(examples) * dev_fraction))
    split = min(split, len(examples) - 1)  # ensure at least 1 training example
    return examples[split:], examples[:split]  # train, dev
    # return examples[2:7], examples[:2]  # train = next 5, dev = first 2


trainset, devset = load_dataset()  # default dev_fraction=0.1 (10%)

# ------------------------------------------------------------------
# 3. Metric + feedback for GEPA
# ------------------------------------------------------------------
def _match(pred, gold):
    return (pred or "").strip().lower() == (gold or "").strip().lower()


def metric_with_feedback(example, pred, *_):
    gold = example
    ok_name = _match(pred.name, gold.name)
    ok_dob = _match(pred.date_of_birth, gold.date_of_birth)
    ok_id = _match(pred.id_number, gold.id_number)
    ok_father = _match(pred.father_name, gold.father_name)

    score = (ok_name + ok_dob + ok_id + ok_father) / 4.0

    # Build feedback only for fields that failed
    feedback_parts = []
    if not ok_name:
        feedback_parts.append(
            f"Wrong name → predicted '{pred.name}', gold '{gold.name}'."
        )
    if not ok_dob:
        feedback_parts.append(
            f"Wrong date_of_birth → predicted '{pred.date_of_birth}', "
            f"gold '{gold.date_of_birth}'."
        )
    if not ok_id:
        feedback_parts.append(
            f"Wrong id_number → predicted '{pred.id_number}', "
            f"gold '{gold.id_number}'."
        )
    if not ok_father and gold.father_name:
        feedback_parts.append("Father’s name missing/incorrect.")

    feedback = " | ".join(feedback_parts) or "All fields correct."
    return dspy.Prediction(score=score, feedback=feedback)

# ------------------------------------------------------------------
# 3. Metric + feedback for GEPA (with vision LM feedback)
# ------------------------------------------------------------------

class VisionFeedbackSignature(dspy.Signature):
    """Analyze image and extraction errors to provide corrective feedback."""
    
    image_url: dspy.Image = dspy.InputField(desc="PAN card image to analyze")
    extraction_errors: str = dspy.InputField(desc="Current extraction errors and mismatches")
    gold_data: str = dspy.InputField(desc="Ground truth data for reference")
    corrective_feedback: str = dspy.OutputField(desc="Specific feedback on how to improve extraction from this image")

def metric_with_vision_feedback(example, pred, *_):
    gold = example
    ok_name = _match(pred.name, gold.name)
    ok_dob = _match(pred.date_of_birth, gold.date_of_birth)
    ok_id = _match(pred.id_number, gold.id_number)
    # ok_father = _match(pred.father_name, gold.father_name)

    score = (ok_name + ok_dob + ok_id ) / 3.0

    # Build basic feedback for fields that failed
    feedback_parts = []
    if not ok_name:
        feedback_parts.append(
            f"Wrong name → predicted '{pred.name}', gold '{gold.name}'."
        )
    if not ok_dob:
        feedback_parts.append(
            f"Wrong date_of_birth → predicted '{pred.date_of_birth}', "
            f"gold '{gold.date_of_birth}'."
        )
    if not ok_id:
        feedback_parts.append(
            f"Wrong id_number → predicted '{pred.id_number}', "
            f"gold '{gold.id_number}'."
        )
    # if not ok_father and gold.father_name:
    #     feedback_parts.append("Father's name missing/incorrect.")

    basic_feedback = " | ".join(feedback_parts) or "All fields correct."
    
    # Add vision-based feedback if there are errors
    vision_feedback = ""
    if feedback_parts:  # Only call vision LM if there are errors
        try:
            # Configure vision LM for feedback
            vision_lm = dspy.LM(
                api_base="https://openrouter.ai/api/v1",
                model="openai/openai/gpt-5-mini",  # Vision-capable model
                api_key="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",
                max_tokens= 20000,
                temperature= 1
            )
            
            # Create feedback predictor
            feedback_predictor = dspy.Predict(VisionFeedbackSignature,lm=vision_lm)
            
            # Prepare error description
            errors_description = "; ".join(feedback_parts)
            gold_data_str = f"Name: {gold.name}, DOB: {gold.date_of_birth}, PAN: {gold.id_number}"
            
            # Get vision-based feedback
            image = dspy.Image.from_url(example.image_url)
            vision_response = feedback_predictor(
                image_url=image,
                extraction_errors=errors_description,
                gold_data=gold_data_str
            )
            
            vision_feedback = f" | Vision analysis: {vision_response.corrective_feedback}"
            
        except Exception as e:
            vision_feedback = f" | Vision feedback failed: {str(e)}"
    
    final_feedback = basic_feedback + vision_feedback
    
    return dspy.Prediction(score=score, feedback=final_feedback)

# ------------------------------------------------------------------
# 4. GEPA optimiser
# ------------------------------------------------------------------
def optimise_extractor(budget="auto_light"):
    # 4-a) choose a vision-capable LM (configure your own key)
    lm = dspy.LM(
        api_base="https://openrouter.ai/api/v1",
        model="openai/meta-llama/llama-4-maverick",  # any image-enabled model
        api_key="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",
        max_tokens=600,
        temperature=0.2,
    )
    dspy.settings.configure(lm=lm)

    # 4-b) wrap the baseline into a DSPy program
    extractor = DocumentInfoExtractor()

    # 4-c) run GEPA
    optimizer = dspy.GEPA(
        metric=metric_with_vision_feedback,
        # auto="light",
        # max_full_evals=2,
        max_metric_calls=20,
        num_threads=1,
        reflection_lm=dspy.LM(
            api_base="https://openrouter.ai/api/v1",
            model="openai/openai/gpt-5-mini", 
            api_key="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",
            max_tokens=40000,
            temperature=1),
        track_stats=True,
        use_merge=True,
        log_dir="gepa_runs"
    )

    best_program = optimizer.compile(
        extractor,
        trainset=trainset,
        valset=devset,  # tiny dev set
    )

    return best_program



if __name__ == "__main__":
    best = optimise_extractor()
    print("\n>> Optimised prompts:")
    for name, pred in best.named_predictors():  # <-- Add parentheses!
        print(f"\nPredictor: {name}\n{'-' * 40}\n{pred.signature.instructions}")
