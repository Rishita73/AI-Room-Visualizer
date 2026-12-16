r"""
Shared set-up for the tests. Run them from the project folder with:

    venv\Scripts\python -m pytest              (everything, about a minute)
    venv\Scripts\python -m pytest -m "not slow" (skips the AI model test)
"""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the tile catalogue is looked up relative to the project folder

# Test what customers get, whatever is set on this computer
for setting in ("DEV_TOOLS", "ALLOWED_ORIGINS", "BUILDSY_LEAD_WEBHOOK_URL"):
    os.environ.pop(setting, None)


@pytest.fixture(scope="session")
def server():
    """The server module. Importing it loads the AI models once for the whole run."""
    import server as server_module
    return server_module


@pytest.fixture
def client(server, tmp_path, monkeypatch):
    """A test browser talking to the server. Enquiries go to a temporary file, never to leads/."""
    from fastapi.testclient import TestClient

    monkeypatch.setattr(server, "LEADS_FILE", str(tmp_path / "leads" / "quote_leads.jsonl"))
    monkeypatch.setattr(server.lead_limit, "_seen", {})
    with TestClient(server.app) as test_client:
        yield test_client
