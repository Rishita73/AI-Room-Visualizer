"""Runs the quote calculation tests (tests/quote.test.js) with Node.js, so one pytest run checks everything."""

import shutil
import subprocess

import pytest

from conftest import ROOT


def test_quote_calculation():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js isn't installed, so the quote tests can't run.")
    run = subprocess.run([node, "--test", "tests/quote.test.js"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
