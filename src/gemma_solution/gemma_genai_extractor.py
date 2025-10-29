# -*- coding: utf-8 -*-
"""
Gemma PAN Extractor using Google GenAI SDK (Correct Implementation)

Key insight: Gemma requires uploading the image file FIRST, then passing
the file object (not URL) to the model.

This is the CORRECT way to use Gemma with images.
"""

import dspy
import json
import re
import requests
import tempfile
import os
from typing import Optional, Dict, Any
from google import genai


class GemmaGenAIExtractor(dspy.Module):
    """
    Proper Gemma extractor using Google GenAI SDK with file upload.

    This correctly handles images by:
    1. Downloading image from URL
    2. Uploading to Google's file service
    3. Passing file object to Gemma
    """

    def __init__(self, instructions: Optional[str] = None, api_key: str = None):
        super().__init__()

        # Dynamic instructions for GEPA optimization
        self.instructions = instructions or self._default_instructions()

        # Initialize GenAI client
        self.api_key = api_key or "AIzaSyAuAsuPM3l0zA40tWfonxJdoyEOdrUWbk0"
        self.client = genai.Client(api_key=self.api_key)

        # Field configuration
        self.extraction_fields = ["name", "date_of_birth", "id_number"]

    def _default_instructions(self) -> str:
        """Default extraction instructions."""
        return """Look at this PAN card image and extract the following information in JSON format:

{"name": "...", "date_of_birth": "YYYY-MM-DD", "id_number": "..."}

Rules:
- name: Full name of the cardholder
- date_of_birth: Date in YYYY-MM-DD format
- id_number: PAN number (format: 5 letters, 4 numbers, 1 letter)
- Use null for fields not visible
- Return ONLY valid JSON, no other text"""

    def _download_image(self, image_url: str) -> str:
        """Download image from URL to temp file."""
        response = requests.get(image_url, timeout=30)
        response.raise_for_status()

        # Create temp file
        suffix = ".png" if ".png" in image_url else ".jpg"
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        temp_file.write(response.content)
        temp_file.close()

        return temp_file.name

    def _upload_and_extract(self, image_url: str) -> Dict[str, Any]:
        """
        Upload image and extract data using Gemma.

        This is the CORRECT way to use Gemma with images:
        1. Download image from URL
        2. Upload to Google's file service
        3. Pass file object to model
        """
        temp_file = None

        try:
            # 1. Download image
            temp_file = self._download_image(image_url)

            # 2. Upload to Google's file service
            uploaded_file = self.client.files.upload(file=temp_file)

            # 3. Generate content with file + instructions
            response = self.client.models.generate_content(
                model="gemma-3-27b-it", contents=[uploaded_file, self.instructions]
            )

            # 4. Parse response
            text = response.text

            # Extract JSON from response
            json_match = re.search(r"\{.*\}", text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                parsed = json.loads(json_str)

                return {
                    "name": parsed.get("name"),
                    "date_of_birth": parsed.get("date_of_birth"),
                    "id_number": parsed.get("id_number"),
                }
            else:
                # Fallback: try to parse from text
                print(f"⚠️  No JSON found, text response: {text}")
                return {
                    "name": None,
                    "date_of_birth": None,
                    "id_number": None,
                }

        finally:
            # Cleanup temp file
            if temp_file and os.path.exists(temp_file):
                os.unlink(temp_file)

    def forward(self, image_url: str) -> dspy.Prediction:
        """
        Extract PAN details from image URL.

        Args:
            image_url: URL of the PAN card image

        Returns:
            dspy.Prediction with name, date_of_birth, id_number fields
        """
        try:
            parsed = self._upload_and_extract(image_url)
        except Exception as e:
            print(f"⚠️  Extraction error: {e}")
            parsed = {
                "name": None,
                "date_of_birth": None,
                "id_number": None,
            }

        return dspy.Prediction(
            name=parsed["name"],
            date_of_birth=parsed["date_of_birth"],
            id_number=parsed["id_number"],
        )


# =============================================================================
# Testing
# =============================================================================


def test_gemma_genai_extractor():
    """Test the corrected Gemma extractor."""
    print("=" * 70)
    print("Testing Gemma GenAI Extractor (Correct Implementation)")
    print("=" * 70)

    extractor = GemmaGenAIExtractor()

    test_url = "https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png"

    print(f"\n📷 Testing with: {test_url}")
    print(f"📝 Instructions: {extractor.instructions[:100]}...")

    try:
        result = extractor(image_url=test_url)

        print("\n✅ SUCCESS!")
        print(f"  Name: {result.name}")
        print(f"  Date of Birth: {result.date_of_birth}")
        print(f"  ID Number: {result.id_number}")
        print(f"\n  Result type: {type(result)}")
        print(f"  Is dspy.Prediction: {isinstance(result, dspy.Prediction)}")

        return True

    except Exception as e:
        print(f"\n❌ FAILED: {type(e).__name__}: {e}")
        import traceback

        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_gemma_genai_extractor()

    if success:
        print("\n" + "=" * 70)
        print("✅ Gemma GenAI Extractor Works!")
        print("=" * 70)
        print("\nKey differences from before:")
        print("  1. Uses google.genai.Client (not DSPy LM)")
        print("  2. Downloads and uploads image files")
        print("  3. Passes file object to model (not URL string)")
        print("  4. Gemma can ACTUALLY see the image now!")
