"""Shared test setup: import the project modules and build small settings dicts."""

import copy
import datetime as dt
import os
import sys
import warnings

import pytest

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import parse_config  # noqa: E402

TZ = "America/Vancouver"
MONDAY = dt.date(2026, 12, 7)  # fixed day so results never depend on "today"

BASE = {
    "student": "Test student",
    "ability": "average",
    "stress": "unknown",
    "lambda": 1.0,
    "timezone": TZ,
    "exams": [{
        "name": "DATA310 Final",
        "date": "2026-12-13",
        "concepts": [
            {"name": "Regression", "difficulty": "easy", "pages": 30},
            {"name": "Interactions", "difficulty": "hard", "pages": 60},
            {"name": "Diagnostics", "difficulty": "easy", "pages": 40},
        ],
    }],
    "availability": {
        "study_window": "09:00-22:00",
        "blocked": ["daily 12:00-13:00 Lunch", "Mon,Wed 13:00-14:30 Lecture"],
        "max_block_hours": 2.5,
        "break_minutes": 15,
    },
}


def make_cfg(**changes):
    """A validated settings dict; keyword args override top-level keys."""
    raw = copy.deepcopy(BASE)
    raw.update(changes)
    return parse_config(raw, ROOT)


@pytest.fixture
def cfg():
    return make_cfg()
