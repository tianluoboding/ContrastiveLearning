"""Data loading and preprocessing for CL project."""
from .diabetes_loader import load_diabetes
from .loader import load_and_preprocess
from .pairs import PairSampler
from .text_loader import load_text_all, load_text_and_splits

__all__ = [
    "load_diabetes",
    "load_and_preprocess",
    "load_text_all",
    "load_text_and_splits",
    "PairSampler",
]
