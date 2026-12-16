"""The Google Drive tile catalogue. Google Drive itself is never contacted: its answers are made up here."""

import pytest

from pipeline.drive_sync import DriveCatalogSync


@pytest.fixture
def drive(server, monkeypatch):
    """Lets each test decide what Google Drive answers, and forgets when it was last checked."""
    monkeypatch.setattr(server, "_last_drive_sync", float("-inf"))
    here = DriveCatalogSync().scan_local_catalog()

    def answer(result):
        def sync_catalog(self):
            if isinstance(result, Exception):
                raise result
            return result
        monkeypatch.setattr(DriveCatalogSync, "sync_catalog", sync_catalog)

    answer.here = here
    return answer


def test_catalogue_lists_downloaded_tiles(client):
    catalogue = client.get("/api/catalog").json()
    assert catalogue["count"] == len(catalogue["tiles"]) > 0
    for tile in catalogue["tiles"]:
        assert tile["name"] and tile["price"] > 0
    assert client.get("/" + catalogue["tiles"][0]["img"]).status_code == 200


def test_new_tiles_are_counted(client, drive):
    drive(drive.here + [{"id": "new-1"}, {"id": "new-2"}])
    reply = client.post("/api/catalog/sync").json()
    assert reply["message"] == "2 new tiles added from Google Drive."
    assert reply["count"] == len(drive.here) + 2


def test_nothing_new_is_said_plainly(client, drive):
    drive(drive.here)
    assert client.post("/api/catalog/sync").json()["message"] == \
        f"No new tiles on Google Drive. All {len(drive.here)} are already here."


def test_drive_is_checked_at_most_once_a_minute(client, drive):
    drive(drive.here)
    client.post("/api/catalog/sync")
    drive(RuntimeError("Google Drive should not be asked again"))
    assert client.post("/api/catalog/sync").json()["message"] == \
        f"Google Drive was checked less than a minute ago. All {len(drive.here)} tiles are here."


def test_drive_failure_is_not_reported_as_success(client, drive):
    drive(ConnectionError("no internet"))
    response = client.post("/api/catalog/sync")
    assert response.status_code == 502
    assert response.json()["detail"] == \
        "Google Drive couldn't be reached, so new tiles may be missing. The ones already here still work."
