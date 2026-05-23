#!/usr/bin/env python3
"""Entry point for building form multi-objective optimization.

This script serves as the top-level entry point. Run it from the project root:

    python run_optimization.py --config config.json
    python run_optimization.py --config config.json --resume
    python run_optimization.py --config config.json --mock
    python run_optimization.py --help
"""

import sys
import os

# Ensure the project root is on the Python path
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.main import cli_entry

if __name__ == "__main__":
    cli_entry()
