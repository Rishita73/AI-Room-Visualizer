"""The names of what the room model sees, and which of them tiles must never cover."""

import pytest

from pipeline.labels import FLOOR, NAMES, OBJECTS, RUG, WALL, ids


def test_names_match_the_room_model():
    transformers = pytest.importorskip("transformers")
    try:
        config = transformers.AutoConfig.from_pretrained(
            "nvidia/segformer-b2-finetuned-ade-512-512", local_files_only=True)
    except OSError:
        pytest.skip("The room model isn't downloaded on this computer.")
    assert [config.id2label[i].strip() for i in range(len(config.id2label))] == list(NAMES)


@pytest.mark.parametrize("thing", [
    "person", "sofa", "bed", "table", "stairs", "stairway", "step", "stove", "oven", "dishwasher",
    "kitchen island", "countertop", "bench", "ottoman", "toilet", "bathtub", "cabinet", "plant", "windowpane",
])
def test_tiles_never_cover_people_or_furniture(thing):
    assert ids(thing)[0] in OBJECTS


def test_floor_and_walls_can_be_tiled():
    assert {FLOOR, WALL, RUG}.isdisjoint(OBJECTS)


def test_unknown_names_are_caught():
    with pytest.raises(ValueError):
        ids("window")  # the model calls it "windowpane"
