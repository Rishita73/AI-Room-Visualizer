"""Quote requests from customers: saved exactly as sent, and checked before they are saved."""

import json
from pathlib import Path

import pytest

LEAD = {
    "name": "Test Customer",
    "phone": "+91 98765 43210",
    "email": "test@example.com",
    "city": "Dehradun",
    "surface_mode": "floor",
    "floor_tile": "Classic Beige",
    "room_size": "14 x 12.5 x 8.6 ft (estimated from photo)",
    "net_sqft": 175.0,
    "total_boxes": 6,
    "adhesive_bags": 4,
    "estimated_total_inr": 32112,
}


def saved_leads(server) -> list:
    path = Path(server.LEADS_FILE)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_enquiry_is_saved_as_sent(client, server):
    response = client.post("/api/leads", json=LEAD)
    assert response.status_code == 200
    reference = response.json()["ref_id"]
    assert reference.startswith("REF-BSY-")

    [saved] = saved_leads(server)
    assert saved["ref_id"] == reference
    assert saved["phone"] == "9876543210"
    assert (saved["total_boxes"], saved["adhesive_bags"]) == (6, 4)
    assert saved["net_sqft"] == 175.0 and saved["estimated_total_inr"] == 32112
    assert saved["name"] == "Test Customer" and saved["floor_tile"] == "Classic Beige"


@pytest.mark.parametrize("phone", ["9876543210", "+91 98765 43210", "+91-9876543210", "098765 43210"])
def test_usual_phone_formats_are_accepted(client, server, phone):
    assert client.post("/api/leads", json={**LEAD, "phone": phone}).status_code == 200
    assert saved_leads(server)[-1]["phone"] == "9876543210"


@pytest.mark.parametrize("change, message", [
    ({"name": "   "}, "Please enter your name."),
    ({"phone": "abc"}, "Please enter a 10-digit phone number."),
    ({"phone": "98765"}, "Please enter a 10-digit phone number."),
    ({"email": "not-an-email"}, "Please check your email address."),
    ({"total_boxes": -1}, "total_boxes"),
    ({"estimated_total_inr": "lots"}, "estimated_total_inr"),
])
def test_bad_enquiries_are_refused(client, server, change, message):
    response = client.post("/api/leads", json={**LEAD, **change})
    assert response.status_code == 422
    assert message in response.json()["detail"]
    assert saved_leads(server) == []


def test_extra_spaces_and_long_text_are_tidied(client, server):
    client.post("/api/leads", json={**LEAD, "name": "  Test    Customer ", "notes": "x" * 2000})
    saved = saved_leads(server)[-1]
    assert saved["name"] == "Test Customer"
    assert len(saved["notes"]) == 500


def test_oversized_enquiries_are_stopped(client, server):
    response = client.post("/api/leads", json={**LEAD, "notes": "x" * 40_000})
    assert response.status_code == 413
    assert saved_leads(server) == []


def test_one_visitor_cannot_flood_the_enquiries(client, server):
    for _ in range(20):
        assert client.post("/api/leads", json=LEAD).status_code == 200
    response = client.post("/api/leads", json=LEAD)
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) > 0
    assert len(saved_leads(server)) == 20
