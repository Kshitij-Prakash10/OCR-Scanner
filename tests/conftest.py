"""Run the tests against the installed package, or against src/ when it is not installed."""
import importlib.util
import os
import sys

if importlib.util.find_spec("ocr_scanner") is None:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
