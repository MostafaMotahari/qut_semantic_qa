#!/usr/bin/env python3
"""
Main entry point for QUT Semantic QA backend server.
Runs the interactive workflow Web UI and API services.
"""

import sys
from pathlib import Path

# Add backend directory to sys.path
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from pipeline.web_server import main

if __name__ == "__main__":
    main()
