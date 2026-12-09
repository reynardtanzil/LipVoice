"""Tambahkan root repo ke sys.path agar `python scripts/xxx.py` bisa import paket lipvoice."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
