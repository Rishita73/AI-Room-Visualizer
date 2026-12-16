"""
What each number in the room model's answer stands for (the 150 things of the ADE20K list), and which of
them the visualizer must keep in front of the tiles. Always go through ids(): the numbers follow no
pattern, and a wrong one is easy to miss.
"""

NAMES = (
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "windowpane", "grass",
    "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain", "chair",
    "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field",
    "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub", "railing", "cushion",
    "base", "box", "column", "signboard", "chest of drawers", "counter", "sand", "sink", "skyscraper", "fireplace",
    "refrigerator", "grandstand", "path", "stairs", "runway", "case", "pool table", "pillow", "screen door", "stairway",
    "river", "bridge", "bookcase", "blind", "coffee table", "toilet", "flower", "book", "hill", "bench",
    "countertop", "stove", "palm", "kitchen island", "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel",
    "bus", "towel", "light", "truck", "tower", "chandelier", "awning", "streetlight", "booth", "television receiver",
    "airplane", "dirt track", "apparel", "pole", "land", "bannister", "escalator", "ottoman", "bottle", "buffet",
    "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer", "plaything", "swimming pool",
    "stool", "barrel", "basket", "waterfall", "tent", "bag", "minibike", "cradle", "oven", "ball",
    "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle", "lake", "dishwasher",
    "screen", "blanket", "sculpture", "hood", "sconce", "vase", "traffic light", "tray", "ashcan", "fan",
    "pier", "crt screen", "plate", "monitor", "bulletin board", "shower", "radiator", "glass", "clock", "flag",
)


def ids(*names) -> list:
    return [NAMES.index(name) for name in names]


WALL, FLOOR, CEILING, RUG, BED = ids("wall", "floor", "ceiling", "rug", "bed")

# Outdoor ground and water. Indoors, this is what the model calls some shiny or patterned floors.
FLOOR_LOOKALIKES = ids("road", "grass", "sidewalk", "earth", "water", "sea", "field", "sand", "path", "runway",
                       "river", "dirt track", "land", "swimming pool", "lake", "stage", "pier")

# Everything else is a thing in the room (or the view through its window) that tiles must not cover
OBJECTS = [i for i in range(len(NAMES)) if i not in (WALL, FLOOR, RUG, *FLOOR_LOOKALIKES)]

# Soft furniture, where gaps between cushions and seams belong to the furniture
SEATING = ids("bed", "chair", "sofa", "armchair", "seat", "cushion", "pillow", "bench", "swivel chair", "ottoman")

# Solid furniture, where only thin gaps are closed
SOLID_FURNITURE = ids("cabinet", "table", "shelf", "desk", "wardrobe", "bathtub", "chest of drawers", "counter",
                      "sink", "fireplace", "refrigerator", "screen door", "bookcase", "coffee table", "toilet",
                      "countertop", "stove", "kitchen island", "bar", "television receiver", "buffet", "washer",
                      "oven", "dishwasher")

# Things that hang on a wall and throw a soft shadow on it
CLOTHES = ids("apparel")
WALL_DECOR = ids("painting", "poster", "signboard", "bulletin board")
