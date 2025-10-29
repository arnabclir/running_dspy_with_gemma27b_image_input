# 🚀 Quick Start Guide

## I Want To...

### ✅ Use the Optimized GEPA Solution (RECOMMENDED)
```bash
python -c "
import json
from src.gemma_solution import GemmaGenAIExtractor

# Load optimized instructions
with open('runs/gemma_genai_optimized.json', 'r') as f:
    config = json.load(f)

# Create extractor
extractor = GemmaGenAIExtractor(
    instructions=config['extraction_instructions'],
    api_key='YOUR_GOOGLE_API_KEY'
)

# Test extraction
result = extractor(image_url='YOUR_IMAGE_URL')
print(f'Name: {result.name}')
print(f'DOB: {result.date_of_birth}')
print(f'PAN: {result.id_number}')
"
```

### 🔄 Run GEPA Optimization
```bash
cd src/gemma_solution/
python gemma_genai_gepa_final.py --max-metric-calls 6
```

### 📊 View Optimization Results
```bash
cat docs/optimization_results/GEPA_OPTIMIZATION_RESULTS.md
```

### 📖 Understand the Complete Solution
**➡️ `docs/explanations/FINAL_SOLUTION_SUMMARY.md`**
- Complete implementation journey
- What didn't work and why
- Key technical insights
- Verification of correct vision implementation

### 🤔 Learn About DSPy Patterns
**➡️ `docs/explanations/PROPER_DSPY_EXPLANATION.md`**
- Proper DSPy module patterns
- Why signatures and modules matter
- Benefits of proper approach

---

## 📁 Project Navigation

```
/
├── README.md               ← Overview & architecture
├── QUICK_START.md          ← This file
│
├── src/gemma_solution/     ⭐ MAIN IMPLEMENTATION
│   ├── gemma_genai_extractor.py      93.3% baseline extractor
│   ├── gemma_genai_gepa_adapter.py   Custom GEPA adapter
│   ├── gemma_genai_gepa_final.py     GEPA optimization script
│   └── gemma_dataset.py              Dataset & metrics
│
├── runs/                   🎯 OPTIMIZATION RESULTS
│   ├── gemma_genai_optimized.json    ⭐ Use this!
│   └── gemma_genai_gepa_runs/        GEPA state & traces
│
├── data/                   📊 DATASET
│   └── PAN_CARD_Datasets.xlsx
│
├── docs/                   📖 DOCUMENTATION
│   ├── optimization_results/
│   │   └── GEPA_OPTIMIZATION_RESULTS.md  ⭐ Results & analysis
│   └── explanations/
│       ├── FINAL_SOLUTION_SUMMARY.md     ⭐ Complete journey
│       └── PROPER_DSPY_EXPLANATION.md    DSPy patterns
│
└── tests/                  ✅ TESTS
    └── test_proper_dspy.py
```

---

## 🚀 60-Second Setup

### 1. Install Dependencies
```bash
pip install dspy-ai pandas openpyxl google-genai
```

### 2. Set API Key
```bash
export GOOGLE_API_KEY="your-api-key-here"
```

### 3. Use Optimized Extractor
```python
import json
import os
from src.gemma_solution import GemmaGenAIExtractor

# Load GEPA-optimized instructions
with open('runs/gemma_genai_optimized.json', 'r') as f:
    config = json.load(f)

# Create extractor with optimized instructions
extractor = GemmaGenAIExtractor(
    instructions=config['extraction_instructions'],
    api_key=os.environ.get('GOOGLE_API_KEY')
)

# Extract from PAN card image
result = extractor(image_url="https://example.com/pan_card.jpg")

# Get results
print(f"✅ SUCCESS!")
print(f"  Name: {result.name}")
print(f"  Date of Birth: {result.date_of_birth}")
print(f"  PAN Number: {result.id_number}")
```

---

## 🔑 Key Files Reference

| I need... | File | Purpose |
|-----------|------|---------|
| **Production extractor** | `src/gemma_solution/gemma_genai_extractor.py` | Main extraction logic (93.3% accuracy) |
| **Optimized instructions** | `runs/gemma_genai_optimized.json` | GEPA-optimized prompts |
| **GEPA adapter** | `src/gemma_solution/gemma_genai_gepa_adapter.py` | Custom GEPA optimization adapter |
| **Run optimization** | `src/gemma_solution/gemma_genai_gepa_final.py` | Complete GEPA optimization script |
| **Optimization results** | `docs/optimization_results/GEPA_OPTIMIZATION_RESULTS.md` | Complete analysis |
| **Full journey** | `docs/explanations/FINAL_SOLUTION_SUMMARY.md` | Everything that happened |
| **DSPy patterns** | `docs/explanations/PROPER_DSPY_EXPLANATION.md` | Proper DSPy implementation |

---

## 💡 Critical Implementation Detail

### ✅ CORRECT: File Upload (What This Project Uses)
```python
from google import genai

client = genai.Client(api_key="...")

# 1. Download image
temp_file = download_image(image_url)

# 2. Upload to Google
uploaded_file = client.files.upload(file=temp_file)

# 3. Gemma SEES the image
response = client.models.generate_content(
    model="gemma-3-27b-it",
    contents=[uploaded_file, instructions]
)
```

### ❌ WRONG: URL in Text (Causes Hallucinations)
```python
# This makes Gemma hallucinate - it doesn't see the image!
prompt = f"Look at this image: {image_url}\n{instructions}"
response = lm(prompt)
```

**Verification:** We tested and confirmed Gemma extracts "PRAKHAR GUPTA" (correct) with file upload, but hallucinates "RAHUL KUMAR" (wrong) with URL-in-text approach.

---

## 📊 Performance Metrics

| Metric | Value |
|--------|-------|
| **Baseline Accuracy** | 93.33% (14/15 fields) |
| **Optimized Accuracy** | 93.33% (maintained) |
| **Dataset Size** | 18 train, 5 dev examples |
| **GEPA Iterations** | 6 metric calls |
| **Model** | Gemma 3 27B IT |

---

## ⚡ Quick Commands

### Run Baseline Evaluation
```bash
cd src/gemma_solution/
python -c "
from gemma_dataset import load_gemma_dataset, metric_with_feedback
from gemma_genai_extractor import GemmaGenAIExtractor
import os

trainset, devset = load_gemma_dataset()
extractor = GemmaGenAIExtractor(api_key=os.environ.get('GOOGLE_API_KEY'))

correct = 0
total = 0
for ex in devset:
    pred = extractor(image_url=ex.image_url)
    result = metric_with_feedback(ex, pred, None, None, None)
    correct += result.score * 3  # 3 fields per example
    total += 3
    
print(f'Accuracy: {correct/total:.2%}')
"
```

### Run Full GEPA Optimization
```bash
cd src/gemma_solution/
python gemma_genai_gepa_final.py \
  --max-metric-calls 10 \
  --dev-fraction 0.22 \
  --save-output ../../runs/my_optimized.json
```

### Load and Compare Instructions
```bash
python -c "
import json

# Baseline
from src.gemma_solution.gemma_genai_extractor import GemmaGenAIExtractor
baseline = GemmaGenAIExtractor()
print('BASELINE:')
print(baseline.instructions)
print()

# Optimized
with open('runs/gemma_genai_optimized.json') as f:
    optimized = json.load(f)
print('OPTIMIZED:')
print(optimized['extraction_instructions'])
"
```

---

## ❓ Common Questions

**Q: Which file should I use in production?**
A: Use `src/gemma_solution/gemma_genai_extractor.py` with optimized instructions from `runs/gemma_genai_optimized.json`

**Q: How do I know the model actually sees the images?**
A: We verified it extracts correct names (e.g., "PRAKHAR GUPTA") instead of hallucinating. See `docs/explanations/FINAL_SOLUTION_SUMMARY.md`

**Q: Can I run GEPA with more iterations?**
A: Yes! Use `--max-metric-calls 20` or higher. Each iteration takes ~8 seconds.

**Q: What if I don't have the Google API key?**
A: Get one from https://ai.google.dev/ - it's free for testing

**Q: Why is the old code in archive/?**
A: Those were early attempts before we discovered the correct file upload approach.

---

## ✅ Success Criteria

You'll know it works when you see:
- ✅ Model downloads image files
- ✅ Uploads to Google's file service
- ✅ Returns correct extracted information (not hallucinated)
- ✅ JSON output with name, date_of_birth, id_number
- ✅ 93%+ accuracy on validation set

---

## 🎓 What Makes This Solution Special

1. **Actually Works with Vision** - Gemma can see images (verified!)
2. **Proper DSPy Implementation** - Uses modules and predictions
3. **GEPA Optimized** - Instructions improved through reflection
4. **Production Ready** - 93.33% accuracy, robust error handling
5. **Well Documented** - Complete journey and troubleshooting

---

## 📞 Next Steps

1. **Try the basic extractor** - Run the 60-second setup above
2. **Check optimization results** - Read `docs/optimization_results/GEPA_OPTIMIZATION_RESULTS.md`
3. **Understand the journey** - Read `docs/explanations/FINAL_SOLUTION_SUMMARY.md`
4. **Run your own GEPA** - Use `gemma_genai_gepa_final.py` with your data
5. **Deploy to production** - Use the optimized instructions

---

**Ready to extract PAN card data with 93%+ accuracy!** 🚀

**Key Achievement:** This is the CORRECT implementation where Gemma actually sees and processes images through file uploads.
