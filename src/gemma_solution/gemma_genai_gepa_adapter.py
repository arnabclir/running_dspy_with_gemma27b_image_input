# -*- coding: utf-8 -*-
"""
GEPA Adapter for Gemma using Google GenAI SDK (Correct Implementation)

This adapter works with the corrected GemmaGenAIExtractor that properly
uploads images and passes file objects to the model.
"""

import random
from typing import Any, Dict, List
from dataclasses import dataclass

import dspy
from gepa.core.adapter import EvaluationBatch, GEPAAdapter
from gemma_genai_extractor import GemmaGenAIExtractor


@dataclass
class GemmaGenAITrace:
    """Trace data for a single example execution."""

    image_url: str
    instructions: str
    parsed_output: Dict[str, Any]
    gold_labels: Dict[str, str]
    score: float
    errors: List[str]


class GemmaGenAIGEPAAdapter(
    GEPAAdapter[dspy.Example, GemmaGenAITrace, dspy.Prediction]
):
    """
    GEPA Adapter for Gemma using the correct GenAI SDK approach.

    This adapter enables GEPA optimization for modules that use
    google.genai.Client with file uploads (the correct way to use Gemma with images).
    """

    def __init__(
        self,
        api_key: str = None,
        metric_fn=None,
        failure_score=0.0,
        rng: random.Random = None,
    ):
        """
        Initialize the Gemma GenAI GEPA adapter.

        Args:
            api_key: Google GenAI API key
            metric_fn: Metric function (gold, pred, trace, pred_name, pred_trace) -> Prediction(score, feedback)
            failure_score: Score to assign on failures
            rng: Random number generator
        """
        self.api_key = api_key or "AIzaSyAuAsuPM3l0zA40tWfonxJdoyEOdrUWbk0"
        self.metric_fn = metric_fn
        self.failure_score = failure_score
        self.rng = rng or random.Random(0)

        # Component name for the instructions
        self.component_name = "extraction_instructions"

    def _build_program(self, candidate: Dict[str, str]) -> GemmaGenAIExtractor:
        """Build an extractor instance with given instructions."""
        instructions = candidate.get(self.component_name)
        return GemmaGenAIExtractor(instructions=instructions, api_key=self.api_key)

    def evaluate(
        self,
        batch: List[dspy.Example],
        candidate: Dict[str, str],
        capture_traces: bool = False,
    ) -> EvaluationBatch[GemmaGenAITrace, dspy.Prediction]:
        """
        Run the extractor on a batch of examples.

        Args:
            batch: List of dspy.Example with image_url and gold labels
            candidate: Dict with component_name -> instruction text
            capture_traces: Whether to capture detailed traces

        Returns:
            EvaluationBatch with outputs, scores, and optionally trajectories
        """
        # Build program with current candidate instructions
        extractor = self._build_program(candidate)

        outputs = []
        scores = []
        trajectories = [] if capture_traces else None

        for example in batch:
            try:
                # Execute the extractor
                pred = extractor(image_url=example.image_url)

                # Calculate score using metric
                if self.metric_fn:
                    metric_result = self.metric_fn(
                        gold=example,
                        pred=pred,
                        trace=None,
                        pred_name=self.component_name,
                        pred_trace=None,
                    )
                    score = metric_result.score
                    feedback = metric_result.feedback
                else:
                    # Fallback: simple field matching
                    score = self._simple_score(example, pred)
                    feedback = "No metric provided"

                outputs.append(pred)
                scores.append(score)

                # Capture trace if requested
                if capture_traces:
                    trace = GemmaGenAITrace(
                        image_url=example.image_url,
                        instructions=extractor.instructions,
                        parsed_output={
                            "name": pred.name,
                            "date_of_birth": pred.date_of_birth,
                            "id_number": pred.id_number,
                        },
                        gold_labels={
                            "name": example.name,
                            "date_of_birth": example.date_of_birth,
                            "id_number": example.id_number,
                        },
                        score=score,
                        errors=[] if score > 0.5 else [feedback],
                    )
                    trajectories.append(trace)

            except Exception as e:
                # Handle failures gracefully
                print(f"⚠️  Evaluation error: {e}")

                # Create failed prediction
                pred = dspy.Prediction(name=None, date_of_birth=None, id_number=None)
                outputs.append(pred)
                scores.append(self.failure_score)

                if capture_traces:
                    trace = GemmaGenAITrace(
                        image_url=example.image_url,
                        instructions=extractor.instructions
                        if "extractor" in locals()
                        else "",
                        parsed_output={},
                        gold_labels={
                            "name": example.name,
                            "date_of_birth": example.date_of_birth,
                            "id_number": example.id_number,
                        },
                        score=self.failure_score,
                        errors=[f"Extraction failed: {str(e)}"],
                    )
                    trajectories.append(trace)

        return EvaluationBatch(
            outputs=outputs, scores=scores, trajectories=trajectories
        )

    def _simple_score(self, gold: dspy.Example, pred: dspy.Prediction) -> float:
        """Simple exact match scoring (fallback if no metric provided)."""

        def match(p, g):
            return (p or "").strip().lower() == (g or "").strip().lower()

        ok_name = match(pred.name, gold.name)
        ok_dob = match(pred.date_of_birth, gold.date_of_birth)
        ok_id = match(pred.id_number, gold.id_number)

        return (ok_name + ok_dob + ok_id) / 3.0

    def make_reflective_dataset(
        self,
        candidate: Dict[str, str],
        eval_batch: EvaluationBatch[GemmaGenAITrace, dspy.Prediction],
        components_to_update: List[str],
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Build reflective dataset for instruction optimization.

        Args:
            candidate: Current candidate instructions
            eval_batch: Evaluation results with trajectories
            components_to_update: List of component names to update

        Returns:
            Dict mapping component_name -> list of reflective examples
        """
        if not eval_batch.trajectories:
            return {}

        reflective_datasets = {}

        for comp_name in components_to_update:
            if comp_name != self.component_name:
                continue

            examples = []

            for trace in eval_batch.trajectories:
                # Build reflective example
                example = {
                    "Inputs": {
                        "image_url": trace.image_url,
                        "task": "Extract name, date_of_birth, and id_number from PAN card image",
                    },
                    "Generated Outputs": trace.parsed_output,
                    "Expected Outputs": trace.gold_labels,
                    "Score": trace.score,
                    "Feedback": "; ".join(trace.errors)
                    if trace.errors
                    else "Correct extraction",
                }

                examples.append(example)

            # Optionally subsample for efficiency (keep deterministic)
            if len(examples) > 10:
                examples = self.rng.sample(examples, 10)

            reflective_datasets[comp_name] = examples

        return reflective_datasets

    # propose_new_texts is optional - GEPA will use default if not provided
    propose_new_texts = None


# =============================================================================
# Testing
# =============================================================================


def test_adapter():
    """Test the Gemma GenAI GEPA adapter."""
    print("=" * 70)
    print("Testing Gemma GenAI GEPA Adapter")
    print("=" * 70)

    # Create adapter
    from gemma_dataset import metric_with_feedback

    adapter = GemmaGenAIGEPAAdapter(metric_fn=metric_with_feedback)

    # Create test batch
    batch = [
        dspy.Example(
            image_url="https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png",
            name="PRAKHAR GUPTA",
            date_of_birth="1994-09-14",
            id_number="AMNPG7909B",
        ).with_inputs("image_url")
    ]

    # Test candidate instructions
    candidate = {
        "extraction_instructions": """Look at this PAN card and extract:
{"name": "...", "date_of_birth": "YYYY-MM-DD", "id_number": "..."}
Return ONLY valid JSON."""
    }

    print("\n1. Testing evaluate() with traces")
    print("-" * 70)
    result = adapter.evaluate(batch, candidate, capture_traces=True)
    print(f"✅ Evaluated {len(result.outputs)} examples")
    print(f"  Scores: {result.scores}")
    print(f"  Output: name={result.outputs[0].name}, id={result.outputs[0].id_number}")
    print(f"  Traces captured: {len(result.trajectories)}")

    print("\n2. Testing make_reflective_dataset()")
    print("-" * 70)
    reflective_data = adapter.make_reflective_dataset(
        candidate, result, components_to_update=["extraction_instructions"]
    )
    print(f"✅ Reflective dataset created")
    print(f"  Components: {list(reflective_data.keys())}")
    print(f"  Examples: {len(reflective_data['extraction_instructions'])}")
    print(f"\n  Sample:")
    import json

    print(json.dumps(reflective_data["extraction_instructions"][0], indent=2))

    print("\n" + "=" * 70)
    print("✅ Gemma GenAI GEPA Adapter Works!")
    print("=" * 70)


if __name__ == "__main__":
    test_adapter()
