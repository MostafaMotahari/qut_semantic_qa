"""
Worker entry-point — run with:

    taskiq worker app.worker:broker app.tasks.qa_tasks
"""

# Re-export the broker so taskiq CLI can discover it.
from app.core.broker import broker  # noqa: F401

# Importing tasks registers them on the broker.
import app.tasks.qa_tasks  # noqa: F401
