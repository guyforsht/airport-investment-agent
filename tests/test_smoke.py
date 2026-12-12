"""Smoke tests for the project setup. Run these first after cloning.

They check two things the rest of the code takes for granted:
every package in requirements.txt imports, and .env (where the API key
lives) is ignored by git, so the key cannot be committed by accident.
"""
import importlib
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The import name of each package in requirements.txt.
# For some it differs from the pip name: PyYAML -> yaml, beautifulsoup4 -> bs4.
REQUIRED_MODULES = ["pandas", "requests", "bs4", "yaml", "openai", "dotenv", "streamlit"]


@pytest.mark.parametrize("module_name", REQUIRED_MODULES)
def test_required_package_imports(module_name):
    importlib.import_module(module_name)


def test_env_file_is_gitignored():
    ignored_patterns = (PROJECT_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignored_patterns
