"""
Palette Service: 60-30-10 Interior Color Palette Harvester & AI Recommender
Extracts dominant, secondary, and accent colors from permanent room surfaces (woodwork, furniture, decor),
and auto-generates matching designer tile and wall treatment combinations.
"""

from typing import Dict, Any, List, Optional
import cv2
import numpy as np

def rgb_to_hex(rgb: np.ndarray | list[int] | tuple[int, int, int]) -> str:
    arr = np.array(rgb, dtype=np.int32)
    return f"#{int(arr[0]):02x}{int(arr[1]):02x}{int(arr[2]):02x}"

def hex_to_rgb(color_hex: str) -> np.ndarray:
    text = color_hex.replace("#", "")
    if len(text) != 6:
        return np.array([230, 225, 218], dtype=np.uint8)
    return np.array([int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)], dtype=np.uint8)

class PaletteService:
    def __init__(self):
        pass

    def extract_room_palette(
        self,
        room_bgr: np.ndarray,
        floor_mask: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
        k: int = 4
    ) -> Dict[str, Any]:
        """
        Samples unoccluded permanent room elements (doors, headboard, furniture, window frames, decor)
        to identify the baseline architectural color profile using K-Means (K=4).
        """
        H, W = room_bgr.shape[:2]
        room_rgb = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2RGB)

        # Exclude active floor and wall remodeling zones if masks are provided
        exclude_mask = np.zeros((H, W), dtype=bool)
        if floor_mask is not None and np.any(floor_mask > 0):
            exclude_mask |= (floor_mask > 0)
        if wall_mask is not None and np.any(wall_mask > 0):
            exclude_mask |= (wall_mask > 0)

        # Candidate pixels: unoccluded room background & furniture
        include_mask = ~exclude_mask
        if np.count_nonzero(include_mask) < (H * W * 0.05):
            include_mask = np.ones((H, W), dtype=bool)

        stride = max(1, int(np.sqrt((H * W) / 25000)))
        sub_rgb = room_rgb[::stride, ::stride]
        sub_mask = include_mask[::stride, ::stride]
        
        pixels = sub_rgb[sub_mask].astype(np.float32)
        if len(pixels) < 20:
            pixels = room_rgb.reshape(-1, 3).astype(np.float32)[::stride * 2]

        cluster_k = max(2, min(k, len(np.unique(pixels, axis=0))))
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, cluster_k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )

        counts = np.bincount(labels.flatten(), minlength=cluster_k)
        total_px = float(np.sum(counts)) if np.sum(counts) > 0 else 1.0
        ranked_indices = np.argsort(counts)[::-1]

        swatches: List[Dict[str, Any]] = []
        for rank, idx in enumerate(ranked_indices):
            rgb = np.clip(np.round(centers[idx]), 0, 255).astype(int)
            hex_code = rgb_to_hex(rgb)
            swatches.append({
                "rank": rank,
                "rgb": [int(rgb[0]), int(rgb[1]), int(rgb[2])],
                "hex": hex_code,
                "share": round(float(counts[idx]) / total_px, 3)
            })

        dominant = swatches[0] if swatches else {"hex": "#E0DACF", "rgb": [224, 218, 207], "share": 0.60}
        secondary = swatches[1] if len(swatches) > 1 else {"hex": "#5A3D28", "rgb": [90, 61, 40], "share": 0.30}
        accent = swatches[2] if len(swatches) > 2 else {"hex": "#304352", "rgb": [48, 67, 82], "share": 0.10}

        sec_r, sec_g, sec_b = secondary["rgb"]
        is_warm_wood = (sec_r > sec_b + 20) and (sec_r > 70)
        dom_r, dom_g, dom_b = dominant["rgb"]
        is_dark_room = ((dom_r + dom_g + dom_b) / 3.0) < 110.0

        recommendations = self.generate_harmonized_recommendations(
            dominant, secondary, accent, is_warm_wood, is_dark_room
        )

        return {
            "status": "success",
            "swatches": swatches,
            "roles": {
                "dominant": {"role": "Dominant (60%)", "description": "Ambient / Architectural Base Tone", "data": dominant},
                "secondary": {"role": "Secondary (30%)", "description": "Furniture & Woodwork Character", "data": secondary},
                "accent": {"role": "Accent (10%)", "description": "Decorative Contrast / Fixtures", "data": accent},
            },
            "room_context": {
                "is_warm_wood": bool(is_warm_wood),
                "is_dark_room": bool(is_dark_room),
            },
            "recommendations": recommendations
        }

    def generate_harmonized_recommendations(
        self,
        dominant: Dict[str, Any],
        secondary: Dict[str, Any],
        accent: Dict[str, Any],
        is_warm_wood: bool,
        is_dark_room: bool
    ) -> List[Dict[str, Any]]:
        """
        Creates 3 architecturally sound, curated room transformation recipes based on 60-30-10 theory.
        """
        recs = []

        if is_warm_wood:
            recs.append({
                "id": "warm-scandi",
                "name": "Japandi Organic Harmony",
                "subtitle": "Natural balance complementing existing warm woodwork",
                "floor_tile_id": "tile-4",
                "floor_tile_name": "Oak Brown Planks",
                "floor_finish": "satin",
                "wall_tile_id": "tile-3",
                "wall_tile_name": "Warm Lime Wash / Beige",
                "wall_finish": "matte",
                "skirting": "white_oak",
                "rationale": f"Echoes the natural wood grain tones ({secondary['hex']}) with soft diffused matte walls."
            })
            recs.append({
                "id": "luxe-contrast",
                "name": "Italian Luxe Contrast",
                "subtitle": "High-contrast marble to ground rich furniture tones",
                "floor_tile_id": "tile-1",
                "floor_tile_name": "White Statuario Italian Marble",
                "floor_finish": "polished",
                "wall_tile_id": "tile-7",
                "wall_tile_name": "Nero Feature Wall",
                "wall_finish": "matte",
                "skirting": "mdf_dark_grey",
                "rationale": "High-gloss marble adds vertical light bounce and spaciousness against darker room elements."
            })
            recs.append({
                "id": "soft-minimal",
                "name": "Warm Minimalist Terrazzo",
                "subtitle": "Understated contemporary elegance",
                "floor_tile_id": "tile-6",
                "floor_tile_name": "Light Grey Terrazzo",
                "floor_finish": "satin",
                "wall_tile_id": "tile-1",
                "wall_tile_name": "Pure Alabaster Satin",
                "wall_finish": "satin",
                "skirting": "mdf_dark_grey",
                "rationale": "Soft grey aggregates soften the warm tones and create an airy, unified studio ambiance."
            })
        else:
            recs.append({
                "id": "modern-loft",
                "name": "Contemporary Loft",
                "subtitle": "Sleek industrial sophistication",
                "floor_tile_id": "tile-2",
                "floor_tile_name": "Grey Veined Marble",
                "floor_finish": "polished",
                "wall_tile_id": "tile-1",
                "wall_tile_name": "Studio White Matte",
                "wall_finish": "matte",
                "skirting": "mdf_dark_grey",
                "rationale": f"Complements cooler ambient tones ({dominant['hex']}) with crisp architectural lines."
            })
            recs.append({
                "id": "warm-balance",
                "name": "Earthy Warmth Grounding",
                "subtitle": "Introduces welcoming organic warmth into neutral spaces",
                "floor_tile_id": "tile-5",
                "floor_tile_name": "Walnut Natural Planks",
                "floor_finish": "satin",
                "wall_tile_id": "tile-3",
                "wall_tile_name": "Warm Sandstone Finish",
                "wall_finish": "satin",
                "skirting": "white_oak",
                "rationale": "Rich walnut planking grounds the space and elevates interior comfort."
            })
            recs.append({
                "id": "pure-minimal",
                "name": "Monolithic Luxe",
                "subtitle": "Seamless light-amplifying surfaces",
                "floor_tile_id": "tile-1",
                "floor_tile_name": "White Statuario Glazed Marble",
                "floor_finish": "polished",
                "wall_tile_id": "tile-2",
                "wall_tile_name": "Light Grey Vein Feature",
                "wall_finish": "satin",
                "skirting": "mdf_dark_grey",
                "rationale": "Maximizes light distribution across the room with polished reflectivity."
            })

        return recs
