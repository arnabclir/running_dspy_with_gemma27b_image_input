# -*- coding: utf-8 -*-
"""
Final GEPA Optimization for Gemma using Google GenAI SDK

This is the CORRECT implementation that actually works with Gemma vision:
- Uses google.genai.Client with file uploads
- Gemma can ACTUALLY see the images
- Proper GEPA optimization with custom adapter
"""

from gepa.api import optimize as gepa_optimize
from google import genai
from gemma_genai_gepa_adapter import GemmaGenAIGEPAAdapter
from gemma_genai_extractor import GemmaGenAIExtractor
from gemma_dataset import load_gemma_dataset, metric_with_feedback


def run_gepa_gemma_genai(
    max_metric_calls: int = 10,
    dev_fraction: float = 0.22,
    run_dir: str = "gemma_genai_gepa_runs",
    api_key: str = None,
):
    """
    Run GEPA optimization with Gemma using correct GenAI SDK approach.

    Args:
        max_metric_calls: Maximum metric evaluations
        dev_fraction: Fraction for dev set
        run_dir: Log directory
        api_key: Google GenAI API key

    Returns:
        Optimized candidate dict
    """

    api_key = api_key or "AIzaSyAuAsuPM3l0zA40tWfonxJdoyEOdrUWbk0"

    print("=" * 70)
    print("GEPA Optimization for Gemma (Correct GenAI Implementation)")
    print("=" * 70)

    # -------------------------------------------------------------------------
    # 1. Load Dataset
    # -------------------------------------------------------------------------
    print(f"\n📋 Step 1: Loading Dataset (dev_fraction={dev_fraction})")

    trainset, devset = load_gemma_dataset(dev_fraction=dev_fraction)
    print(f"✅ Dataset loaded: {len(trainset)} train, {len(devset)} dev")

    # -------------------------------------------------------------------------
    # 2. Create Custom Adapter
    # -------------------------------------------------------------------------
    print("\n📋 Step 2: Creating Gemma GenAI GEPA Adapter")

    adapter = GemmaGenAIGEPAAdapter(
        api_key=api_key,
        metric_fn=metric_with_feedback,
        failure_score=0.0,
    )
    print("✅ Custom adapter created")
    print(f"   Component to optimize: {adapter.component_name}")

    # -------------------------------------------------------------------------
    # 3. Create Initial Candidate
    # -------------------------------------------------------------------------
    print("\n📋 Step 3: Creating Initial Candidate")

    baseline_extractor = GemmaGenAIExtractor(api_key=api_key)
    initial_candidate = {adapter.component_name: baseline_extractor.instructions}
    print("✅ Initial candidate created")
    print(f"   Instructions preview: {baseline_extractor.instructions[:100]}...")

    # -------------------------------------------------------------------------
    # 4. Configure Reflection LM
    # -------------------------------------------------------------------------
    print("\n📋 Step 4: Configuring Reflection LM")

    # Use Gemma itself for reflection (via GenAI SDK)
    genai_client = genai.Client(api_key=api_key)

    def reflection_lm_function(prompt: str) -> str:
        """Reflection LM using Gemma via GenAI SDK."""
        response = genai_client.models.generate_content(
            model="gemma-3-27b-it", contents=prompt
        )
        return response.text

    print("✅ Using Gemma for reflection (via GenAI SDK)")

    # -------------------------------------------------------------------------
    # 5. Run GEPA Optimization
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("🚀 Starting GEPA Optimization...")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  - Max metric calls: {max_metric_calls}")
    print(f"  - Train examples: {len(trainset)}")
    print(f"  - Dev examples: {len(devset)}")
    print(f"  - Log directory: {run_dir}")
    print(f"  - Using CORRECT Gemma implementation (with file upload)")
    print(f"\nOptimization progress:\n")

    try:
        result = gepa_optimize(
            seed_candidate=initial_candidate,
            adapter=adapter,
            trainset=trainset,
            valset=devset,
            max_metric_calls=max_metric_calls,
            reflection_lm=reflection_lm_function,
            use_merge=True,
            run_dir=run_dir,
            display_progress_bar=True,
        )

        print("\n" + "=" * 70)
        print("✅ GEPA Optimization Complete!")
        print("=" * 70)

        return result.best_candidate

    except Exception as e:
        print(f"\n❌ GEPA optimization failed: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        raise


def display_results(initial_candidate: dict, optimized_candidate: dict):
    """Display optimization results."""
    print("\n" + "=" * 70)
    print("📊 Optimization Results")
    print("=" * 70)

    comp_name = "extraction_instructions"

    print("\n🎯 Optimized Instructions:")
    print("-" * 70)
    print(optimized_candidate.get(comp_name, "N/A"))
    print("-" * 70)

    print("\n📋 Baseline Instructions (for comparison):")
    print("-" * 70)
    print(initial_candidate.get(comp_name, "N/A"))
    print("-" * 70)


def save_results(
    optimized_candidate: dict, filename: str = "gemma_genai_optimized.json"
):
    """Save optimized instructions."""
    import json

    with open(filename, "w") as f:
        json.dump(optimized_candidate, f, indent=2)

    print(f"\n💾 Optimized instructions saved to: {filename}")


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="GEPA optimization for Gemma (correct implementation)"
    )
    parser.add_argument("--max-metric-calls", type=int, default=10)
    parser.add_argument("--dev-fraction", type=float, default=0.22)
    parser.add_argument("--run-dir", default="gemma_genai_gepa_runs")
    parser.add_argument("--save-output", default="gemma_genai_optimized.json")

    args = parser.parse_args()

    # Get baseline for comparison
    baseline = GemmaGenAIExtractor()
    initial_candidate = {"extraction_instructions": baseline.instructions}

    # Run optimization
    optimized_candidate = run_gepa_gemma_genai(
        max_metric_calls=args.max_metric_calls,
        dev_fraction=args.dev_fraction,
        run_dir=args.run_dir,
    )

    # Display results
    display_results(initial_candidate, optimized_candidate)

    # Save output
    save_results(optimized_candidate, args.save_output)

    print("\n" + "=" * 70)
    print("🎉 GEPA Optimization Complete with CORRECT Gemma Implementation!")
    print("=" * 70)
    print(f"\n📁 Logs saved to: {args.run_dir}/")
    print(f"💾 Optimized instructions saved to: {args.save_output}")
    print("\nKey Achievement:")
    print("  ✅ Gemma can ACTUALLY see the images (via file upload)")
    print("  ✅ GEPA optimization works with proper vision support")
    print("  ✅ Using google.genai.Client (correct approach)")
