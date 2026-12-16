"""Visitors get the website itself, never the keys, enquiries, reports or code kept next to it."""

import re

import pytest

from conftest import ROOT

PRIVATE = [
    "/credentials.json",
    "/token.json",
    "/.env",
    "/leads/quote_leads.jsonl",
    "/reports/",
    "/server.py",
    "/Server.py",
    "/traffic.py",
    "/pipeline/labels.py",
    "/requirements.txt",
    "/run.bat",
    "/.git/config",
    "/assets/../server.py",
    "/assets/%2e%2e/server.py",
    "/assets%5C..%5Cserver.py",
    "/images_templates/../token.json",
]


@pytest.mark.parametrize("path", PRIVATE)
def test_private_files_are_not_served(client, path):
    assert client.get(path).status_code == 404


def test_a_new_file_in_the_project_folder_stays_private(client):
    secret = ROOT / "pytest_private_check.json"
    secret.write_text('{"key": "not for visitors"}')
    try:
        assert client.get("/pytest_private_check.json").status_code == 404
    finally:
        secret.unlink()


def test_every_file_the_page_loads_is_served(client):
    page = client.get("/")
    assert page.status_code == 200
    local_files = {
        link.split("?")[0]
        for link in re.findall(r'(?:src|href)="([^"#:]+)"', page.text)
        if not link.startswith("//")
    }
    assert {"app.js", "style.css"} <= local_files
    for link in sorted(local_files):
        assert client.get("/" + link.lstrip("/")).status_code == 200, link


@pytest.mark.parametrize("path", ["/", "/index.html", "/app.js", "/style.css"])
def test_site_updates_reach_returning_visitors(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache"


def test_pictures_can_be_kept_by_the_browser(client):
    response = client.get("/assets/tile_1.png")
    assert response.status_code == 200
    assert "no-cache" not in response.headers.get("cache-control", "")


def test_developer_tools_are_off_for_customers(client, server):
    assert client.get("/health").json()["dev_tools"] is False
    assert "/api/debug_pipeline" not in {route.path for route in server.app.routes}
    assert client.post("/api/debug_pipeline").status_code in (404, 405)


LEAD = {"name": "Test Customer", "phone": "9876543210"}


def test_other_websites_cannot_use_the_api(client):
    response = client.post("/api/leads", json=LEAD,
                           headers={"Origin": "https://example.com", "Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403
    assert response.json()["detail"] == "This website isn't allowed to use the room visualizer."


@pytest.mark.parametrize("origin", ["https://buildsy.in", "https://shop.buildsy.in"])
def test_buildsy_websites_can_use_the_api(client, origin):
    response = client.post("/api/leads", json=LEAD, headers={"Origin": origin, "Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


def test_lookalike_websites_cannot_use_the_api(client):
    response = client.post("/api/leads", json=LEAD,
                           headers={"Origin": "https://buildsy.in.example.com", "Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 403
