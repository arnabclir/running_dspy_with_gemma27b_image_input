"""
Gemma PAN Card Extraction Solution

This package contains the complete implementation of PAN card information
extraction using Gemma 3 27B IT via Google GenAI SDK with GEPA optimization.
"""

from .gemma_genai_extractor import GemmaGenAIExtractor
from .gemma_genai_gepa_adapter import GemmaGenAIGEPAAdapter
from .gemma_dataset import load_gemma_dataset, metric_with_feedback

__all__ = [
    "GemmaGenAIExtractor",
    "GemmaGenAIGEPAAdapter",
    "load_gemma_dataset",
    "metric_with_feedback",
]
