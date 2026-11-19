"""Puts src/ on sys.path so that the tests import pdc_initial without an install."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
