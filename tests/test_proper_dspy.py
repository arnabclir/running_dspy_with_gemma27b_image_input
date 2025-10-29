# -*- coding: utf-8 -*-
"""
Test: Proper DSPy Approach with dspy.Image for Gemma 3 27B IT

This file tests whether Gemma can work with the PROPER DSPy pattern using:
- dspy.Signature with dspy.Image type
- dspy.Predict or dspy.ChainOfThought modules
- No raw LM calls

Goal: Determine if Gemma supports standard DSPy multimodal patterns.
"""

import dspy
import json


# Test 1: Standard DSPy with dspy.Image
print("=" * 70)
print("TEST 1: Standard DSPy with dspy.Image Type")
print("=" * 70)

try:
    # Setup Gemma
    gemma_client = dspy.LM(
        model="gemini/gemma-3-27b-it",
        api_key="AIzaSyAuAsuPM3l0zA40tWfonxJdoyEOdrUWbk0",
        max_tokens=1024,
        temperature=0.1,
        use_structured_output=False,
    )
    dspy.settings.configure(lm=gemma_client)
    print("✅ DSPy configured with Gemma 3 27B IT")

    # Define proper signature with dspy.Image
    class PANExtraction(dspy.Signature):
        """Extract details from a PAN card image."""

        image: dspy.Image = dspy.InputField(desc="PAN card image to analyze")
        name: str = dspy.OutputField(desc="Full name on PAN card")
        father_name: str = dspy.OutputField(desc="Father's name on PAN card")
        date_of_birth: str = dspy.OutputField(desc="Date of birth in YYYY-MM-DD format")
        pan_number: str = dspy.OutputField(desc="PAN number (format: ABCDE1234F)")

    # Create DSPy module
    pan_extractor = dspy.Predict(PANExtraction)

    # Load image using dspy.Image
    test_url = "https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png"
    print(f"📷 Loading image: {test_url}")

    # Try different image loading methods
    try:
        img = dspy.Image(test_url)  # Modern approach
        print("✅ Image loaded using dspy.Image(url)")
    except Exception as e:
        print(f"⚠️  dspy.Image(url) failed: {e}")
        try:
            img = dspy.Image.from_url(test_url)  # Deprecated but might work
            print("✅ Image loaded using dspy.Image.from_url()")
        except Exception as e2:
            print(f"❌ Both image loading methods failed: {e2}")
            raise

    # Call the predictor with proper signature
    print("🔄 Calling dspy.Predict with image input...")
    result = pan_extractor(image=img)

    # Check if we got proper signature output
    print("\n✅ SUCCESS! Proper DSPy signature works with Gemma!")
    print(f"  Name: {result.name}")
    print(f"  Father's Name: {result.father_name}")
    print(f"  Date of Birth: {result.date_of_birth}")
    print(f"  PAN Number: {result.pan_number}")
    print(f"\n📋 Result type: {type(result)}")
    print(f"  Has signature fields: {hasattr(result, 'name')}")

except Exception as e:
    print(f"\n❌ FAILED: {type(e).__name__}: {e}")
    import traceback

    print("\n📋 Full traceback:")
    traceback.print_exc()


# Test 2: Try with ChainOfThought
print("\n" + "=" * 70)
print("TEST 2: DSPy ChainOfThought with dspy.Image")
print("=" * 70)

try:

    class PANExtractionCoT(dspy.Signature):
        """Extract details from a PAN card image with reasoning."""

        image: dspy.Image = dspy.InputField(desc="PAN card image")
        name: str = dspy.OutputField(desc="Full name")
        father_name: str = dspy.OutputField(desc="Father's name")
        date_of_birth: str = dspy.OutputField(desc="Date of birth (YYYY-MM-DD)")
        pan_number: str = dspy.OutputField(desc="PAN number")

    pan_cot = dspy.ChainOfThought(PANExtractionCoT)

    test_url = "https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png"
    img = dspy.Image(test_url)

    print("🔄 Calling dspy.ChainOfThought with image input...")
    result = pan_cot(image=img)

    print("\n✅ SUCCESS! ChainOfThought works with Gemma!")
    if hasattr(result, "reasoning"):
        print(f"  Reasoning: {result.reasoning}")
    print(f"  Name: {result.name}")
    print(f"  Father's Name: {result.father_name}")
    print(f"  Date of Birth: {result.date_of_birth}")
    print(f"  PAN Number: {result.pan_number}")

except Exception as e:
    print(f"\n❌ FAILED: {type(e).__name__}: {e}")
    import traceback

    print("\n📋 Full traceback:")
    traceback.print_exc()


# Test 3: Module-based approach
print("\n" + "=" * 70)
print("TEST 3: Custom DSPy Module with dspy.Image")
print("=" * 70)

try:

    class PANSignature(dspy.Signature):
        """Extract PAN card details."""

        image: dspy.Image = dspy.InputField(desc="PAN card image")
        name: str = dspy.OutputField(desc="Name")
        father_name: str = dspy.OutputField(desc="Father's name")
        date_of_birth: str = dspy.OutputField(desc="DOB (YYYY-MM-DD)")
        pan_number: str = dspy.OutputField(desc="PAN number")

    class PANExtractorModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.predictor = dspy.Predict(PANSignature)

        def forward(self, image_url):
            """Extract PAN details from image URL."""
            img = dspy.Image(image_url)
            return self.predictor(image=img)

    extractor = PANExtractorModule()
    test_url = "https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png"

    print("🔄 Calling custom DSPy Module...")
    result = extractor(image_url=test_url)

    print("\n✅ SUCCESS! Custom Module works with Gemma!")
    print(f"  Name: {result.name}")
    print(f"  Father's Name: {result.father_name}")
    print(f"  Date of Birth: {result.date_of_birth}")
    print(f"  PAN Number: {result.pan_number}")

except Exception as e:
    print(f"\n❌ FAILED: {type(e).__name__}: {e}")
    import traceback

    print("\n📋 Full traceback:")
    traceback.print_exc()


print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print("This test determines if Gemma 3 27B IT supports the PROPER DSPy approach:")
print("- ✅ If tests pass: Gemma works with dspy.Image signatures!")
print("- ❌ If tests fail: Need custom workaround module")
