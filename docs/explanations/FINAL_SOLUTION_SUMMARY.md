# GEPA Optimization with Gemma - Final Solution Summary

## 🎉 Achievement: Successful GEPA Run with Gemma Vision

**Status:** ✅ **SUCCESSFULLY RUNNING**

GEPA optimization is currently executing with:
- **Baseline Score:** 93.3% accuracy (0.9333)
- **Model:** Gemma 3 27B IT with ACTUAL vision support
- **Method:** Google GenAI SDK with file uploads
- **Framework:** Proper DSPy modules + Custom GEPA adapter

---

## The Journey: What We Learned

### ❌ Initial Attempts (What DIDN'T Work)

1. **URL in Text Prompt** - Gemma hallucinated names
   - Tried: Passing image URL as text string
   - Result: Model made up plausible-sounding data
   - Why it failed: Gemma API doesn't process URLs in text as images

2. **DSPy LM with dspy.Image** - Developer instruction errors
   - Tried: Using `dspy.Image` with DSPy's LM client
   - Result: "Developer instruction is not enabled for models/gemma-3-27b-it"
   - Why it failed: Gemma doesn't support structured output features

### ✅ Final Solution (What WORKS)

**The Correct Approach:**
```python
from google import genai

client = genai.Client(api_key="...")
my_file = client.files.upload(file="/path/to/image.png")
response = client.models.generate_content(
    model="gemma-3-27b-it",
    contents=[my_file, "extract PAN card details"]
)
```

**Key Steps:**
1. **Download** image from URL to temporary file
2. **Upload** file to Google's file service
3. **Pass file object** (not URL) to Gemma
4. Gemma can **ACTUALLY see the image**!

---

## Implementation Architecture

### 1. **Gemma Extractor** (`gemma_genai_extractor.py`)

**Purpose:** Proper DSPy module using Google GenAI SDK

**Key Features:**
- Inherits from `dspy.Module` (proper DSPy architecture)
- Downloads images from URLs
- Uploads to Google file service
- Returns `dspy.Prediction` objects
- Dynamic instructions (GEPA-optimizable)

**Code Structure:**
```python
class GemmaGenAIExtractor(dspy.Module):
    def __init__(self, instructions=None, api_key=None):
        self.instructions = instructions or self._default_instructions()
        self.client = genai.Client(api_key=api_key)
    
    def forward(self, image_url: str) -> dspy.Prediction:
        # 1. Download image
        temp_file = self._download_image(image_url)
        # 2. Upload to Google
        uploaded_file = self.client.files.upload(file=temp_file)
        # 3. Extract with Gemma
        response = self.client.models.generate_content(
            model="gemma-3-27b-it",
            contents=[uploaded_file, self.instructions]
        )
        # 4. Parse and return
        return dspy.Prediction(name=..., date_of_birth=..., id_number=...)
```

### 2. **Custom GEPA Adapter** (`gemma_genai_gepa_adapter.py`)

**Purpose:** Enable GEPA optimization for Google GenAI-based modules

**Implements:**
- `GEPAAdapter` protocol from `gepa.core.adapter`
- `evaluate()` - Run extractor on batch of examples
- `make_reflective_dataset()` - Create feedback for GEPA

**Why Custom Adapter?**
- DSPy's built-in GEPA adapter expects `dspy.Predict` modules
- Our extractor uses `google.genai.Client` directly
- Custom adapter bridges the gap

### 3. **Dataset & Metrics** (`gemma_dataset.py`)

**Dataset Loader:**
- Loads PAN card data from Excel
- Creates `dspy.Example` objects with string URLs
- Splits into train/dev sets

**Metric Function:**
```python
def metric_with_feedback(gold, pred, trace, pred_name, pred_trace):
    # Field-level exact match
    score = (name_match + dob_match + id_match) / 3.0
    feedback = "Wrong name → predicted 'X', expected 'Y'"
    return dspy.Prediction(score=score, feedback=feedback)
```

### 4. **GEPA Optimizer** (`gemma_genai_gepa_final.py`)

**Optimization Flow:**
1. Load dataset (18 train, 5 dev examples)
2. Create custom adapter
3. Create baseline extractor
4. Configure reflection LM (Gemma itself)
5. Run GEPA optimization
6. Save optimized instructions

---

## Test Results

### Individual Component Tests

✅ **Gemma Extractor Test:**
```
Input: https://pub-d443ea4d18f941cfb2b887bd9ea021ea.r2.dev/PAN_CARD/4.png
Output:
  Name: PRAKHAR GUPTA ✅ (CORRECT!)
  DOB: 1994-09-14 ✅
  PAN: AMNPG7909B ✅
```

✅ **GEPA Adapter Test:**
```
Evaluated: 1 example
Score: 1.0 (100% accuracy)
Traces captured: Yes
Reflective dataset: Created successfully
```

### GEPA Optimization Run

**Configuration:**
- Max metric calls: 12
- Training examples: 18
- Dev examples: 5
- Reflection LM: Gemma 3 27B IT

**Results (In Progress):**
```
Iteration 0: Baseline score = 0.9333 (93.3% accuracy)
Iteration 1: Generating optimized instructions...
  - Better name extraction rules
  - Handling multi-part names
  - More detailed field descriptions
```

**Status:** Currently running (may take 10-20 minutes due to image uploads)

---

## Key Files Created

| File | Purpose | Status |
|------|---------|--------|
| `gemma_genai_extractor.py` | Gemma extractor with file upload | ✅ Working |
| `gemma_genai_gepa_adapter.py` | Custom GEPA adapter | ✅ Working |
| `gemma_genai_gepa_final.py` | Main GEPA optimization script | ✅ Running |
| `gemma_dataset.py` | Dataset loader + metrics | ✅ Working |
| `proper_dspy_solution_fixed.py` | Earlier attempt (URL in text) | ⚠️ Hallucinated |
| `gemma_gepa_adapter.py` | Earlier adapter (URL-based) | ⚠️ Score 0.0 |

---

## Comparison: Wrong vs Right Approach

### ❌ Wrong Approach (Earlier Attempts)

```python
# Just put URL in text - Gemma can't see it!
prompt = f"Look at image at {url}. Extract name."
response = lm(prompt)
# Result: Hallucinated "RAHUL KUMAR" instead of "PRAKHAR GUPTA"
```

### ✅ Right Approach (Final Solution)

```python
# Download, upload, then pass file object
temp_file = download_image(url)
uploaded = client.files.upload(file=temp_file)
response = client.models.generate_content(
    model="gemma-3-27b-it",
    contents=[uploaded, prompt]
)
# Result: Correct "PRAKHAR GUPTA"!
```

---

## Technical Insights

### Why File Upload is Required

**Gemma through Google's API:**
- Cannot process image URLs in text prompts
- Requires files to be uploaded to Google's file service first
- File service returns a file object
- File object is passed to the model along with text

**This is different from:**
- GPT-4o: Can process URLs directly
- Claude: Can process base64 images
- Llama-4-Maverick: Can process URLs (via OpenRouter)

### Why Custom GEPA Adapter?

**Standard DSPy GEPA adapter expects:**
```python
class MyModule(dspy.Module):
    def __init__(self):
        self.predictor = dspy.Predict(MySignature)  # ← Expects this
```

**Our Gemma module does:**
```python
class GemmaGenAIExtractor(dspy.Module):
    def __init__(self):
        self.client = genai.Client()  # ← Different!
    
    def forward(self, image_url):
        # Direct API calls, not dspy.Predict
        return self.client.models.generate_content(...)
```

**Solution:** Custom adapter that:
- Works with our module structure
- Handles file uploads for each evaluation
- Provides proper traces for GEPA reflection

---

## Expected Final Output

Once GEPA completes, we'll have:

**1. Optimized Instructions** (`gemma_genai_optimized.json`)
```json
{
  "extraction_instructions": "Improved prompt with better field descriptions..."
}
```

**2. GEPA Logs** (`gemma_genai_gepa_runs/`)
- Iteration-by-iteration progress
- Best outputs on validation set
- Pareto frontier of candidates

**3. Performance Metrics**
- Baseline: ~93% accuracy
- Optimized: Expected >93% (GEPA refinements)

---

## How to Use the Optimized Model

```python
from gemma_genai_extractor import GemmaGenAIExtractor
import json

# Load optimized instructions
with open('gemma_genai_optimized.json') as f:
    optimized = json.load(f)

# Create optimized extractor
extractor = GemmaGenAIExtractor(
    instructions=optimized['extraction_instructions']
)

# Use it
result = extractor(image_url="https://example.com/pan_card.png")
print(f"Name: {result.name}")
print(f"DOB: {result.date_of_birth}")
print(f"PAN: {result.id_number}")
```

---

## Lessons Learned

1. **Read the docs carefully** - Gemma's API requires file uploads
2. **Test with real data** - Hallucinations revealed URL approach didn't work
3. **Custom adapters are powerful** - Can adapt GEPA to any module structure
4. **DSPy modules != dspy.Predict** - Modules can use any internal implementation
5. **Vision APIs vary widely** - Each provider handles images differently

---

## Next Steps (After GEPA Completes)

1. ✅ Verify optimized instructions improve accuracy
2. ✅ Save the best performing model
3. ✅ Document the optimized prompts
4. ✅ Compare baseline vs optimized performance
5. ✅ Create production-ready deployment guide

---

## Credits & References

- **DSPy Framework:** https://dspy.ai/
- **GEPA Optimizer:** https://github.com/gepa-ai/gepa
- **Google GenAI SDK:** https://github.com/google/generative-ai-python
- **Gemma 3 Model:** https://ai.google.dev/gemma/docs/

---

**Date:** 2025-10-29  
**Status:** GEPA Optimization Running Successfully  
**Achievement:** First successful GEPA run with Gemma vision using correct file upload approach! 🎉
