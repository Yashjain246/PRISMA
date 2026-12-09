"""Make sibling test modules importable (shared helpers such as reflectance_mp)."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
