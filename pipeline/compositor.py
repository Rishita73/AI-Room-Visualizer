"""
Stage 10: Physically Plausible Visualizer Compositor & 9-Stage Debug Visualizer
"""

import cv2
import numpy as np

PBR_FINISH_PROPERTIES = {
    "glossy": {
        "roughness": 0.15,
        "specular_threshold": 0.70,
        "specular_gain": 0.28,
        "specular_power": 2.2,
        "fresnel_gain": 0.35,
        "diffuse_micro": 0.05
    },
    "polished": {
        "roughness": 0.12,
        "specular_threshold": 0.68,
        "specular_gain": 0.34,
        "specular_power": 2.5,
        "fresnel_gain": 0.40,
        "diffuse_micro": 0.03
    },
    "satin": {
        "roughness": 0.48,
        "specular_threshold": 0.78,
        "specular_gain": 0.14,
        "specular_power": 1.6,
        "fresnel_gain": 0.14,
        "diffuse_micro": 0.08
    },
    "semi-gloss": {
        "roughness": 0.40,
        "specular_threshold": 0.75,
        "specular_gain": 0.18,
        "specular_power": 1.8,
        "fresnel_gain": 0.18,
        "diffuse_micro": 0.06
    },
    "matte": {
        "roughness": 0.95,
        "specular_threshold": 1.0,
        "specular_gain": 0.0,
        "specular_power": 1.0,
        "fresnel_gain": 0.0,
        "diffuse_micro": 0.12
    },
    "rustic": {
        "roughness": 0.98,
        "specular_threshold": 1.0,
        "specular_gain": 0.0,
        "specular_power": 1.0,
        "fresnel_gain": 0.0,
        "diffuse_micro": 0.15
    }
}

def apply_pbr_finish(material_lit: np.ndarray, lighting_ref: np.ndarray, finish: str = "satin", specular_map: np.ndarray = None, is_floor: bool = True, surface_mask: np.ndarray = None) -> np.ndarray:
    """
    Applies a Physically-Based Rendering (PBR) finish matrix to warped materials:
    - Micro-roughness reflection scattering
    - Specular exponent response to macro illumination
    - Depth-aware Fresnel grazing angle sheen (elevated reflectivity towards the horizon)
    - Pure white/ambient light sheen that never introduces old tile patterns
    - Strictly zero sheen addition in shadow/unlit regions to preserve deep physical grounding
    """
    H, W = material_lit.shape[:2]
    norm_finish = str(finish).lower().strip()
    pbr = PBR_FINISH_PROPERTIES.get(norm_finish, PBR_FINISH_PROPERTIES["satin"])

    # Matte and rustic finishes are pure diffuse without specular sheen
    if pbr["specular_gain"] <= 0.0 and pbr["fresnel_gain"] <= 0.0:
        return material_lit

    # 1. Specular response from macro light field or dedicated specular map
    if specular_map is not None:
        raw_spec = np.clip(specular_map, 0.0, 1.0)
    elif lighting_ref is not None:
        th = pbr["specular_threshold"]
        raw_spec = np.clip((lighting_ref - th) / max(0.01, 1.0 - th), 0.0, 1.0)
    else:
        raw_spec = np.zeros((H, W), dtype=np.float32)

    # Specular power curve based on physical roughness
    spec_curve = (raw_spec ** pbr["specular_power"])
    if spec_curve.ndim == 2:
        spec_curve = spec_curve[:, :, None]

    # 2. Depth/Horizon Grazing Fresnel reflection (Schlick approximation)
    fresnel_grazing = np.zeros((H, W, 1), dtype=np.float32)
    if is_floor and surface_mask is not None and np.any(surface_mask > 0):
        ys, _ = np.where(surface_mask > 0)
        y_min = float(np.min(ys))
        y_max = float(np.max(ys))
        y_coords = np.arange(H, dtype=np.float32)[:, None]
        norm_depth = np.clip((y_max - y_coords) / max(1.0, y_max - y_min), 0.0, 1.0)
        fresnel_grazing = ((norm_depth ** 1.8) * pbr["fresnel_gain"])[:, :, None]
    elif not is_floor:
        y_coords = np.arange(H, dtype=np.float32)[:, None]
        norm_depth = np.clip((H - y_coords) / float(H), 0.0, 1.0)
        fresnel_grazing = (norm_depth * (pbr["fresnel_gain"] * 0.4))[:, :, None]

    # Combined PBR Sheen Modulation: Strictly gated by spec_curve so shadows are never washed out
    sheen = (pbr["specular_gain"] + pbr["fresnel_gain"] * fresnel_grazing) * spec_curve
    sheen = np.clip(sheen, 0.0, 0.50)

    highlight = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    result = material_lit.astype(np.float32) * (1.0 - sheen) + highlight * sheen
    return result

class VisualizerCompositor:
    def __init__(self):
        pass

    def composite(self, room_bgr, warped_material, floor_mask, lighting_map=None, shadow_strength=0.55, finish="satin", ao_map=None, fg_alpha=None, specular_map=None, luminance_map=None, contact_shadow_map=None, contact_footprint=None):
        """
        Blends the perspective-warped material into the room photograph with physically plausible lighting,
        luminance modulation (0.4 + 0.6 * luminance_map), contact shadow recreation, natural specular reflections,
        and strict foreground object occlusion shield.
        """
        H, W = room_bgr.shape[:2]
        s_str = float(np.clip(shadow_strength, 0.0, 1.0))

        if luminance_map is not None:
            # Physically grounded luminance modulation with full dynamic range
            eff_gamma = 1.10 * (0.20 + 1.45 * s_str)
            gain = np.clip(luminance_map[..., None], 0.04, 1.0) ** eff_gamma
            material_lit = warped_material.astype(np.float32) * gain

            # Object contact shadows (bed, boxes, footwear) - deepen contact points without brightening
            if contact_shadow_map is not None and contact_footprint is not None and np.any(contact_footprint > 0.01):
                fp = contact_footprint[..., None]
                c_base = 0.20 + 0.80 * np.clip(contact_shadow_map[..., None], 0.0, 1.0)
                c_mod = c_base ** eff_gamma
                contact_target = warped_material.astype(np.float32) * c_mod
                material_lit = np.where(fp > 0.05, np.minimum(material_lit, contact_target), material_lit)

            if ao_map is not None:
                material_lit = material_lit * ao_map[:, :, None]

            combined_lighting = luminance_map
        else:
            combined_lighting = lighting_map.copy() if lighting_map is not None else np.ones((H, W), dtype=np.float32)
            if ao_map is not None:
                combined_lighting = combined_lighting * ao_map

            effective_shadow = (1.0 - shadow_strength) + shadow_strength * combined_lighting
            material_lit = warped_material.astype(np.float32) * effective_shadow[:, :, None]

        # 3. Physically-Based Rendering (PBR) Finish Modulation
        material_lit = apply_pbr_finish(
            material_lit=material_lit,
            lighting_ref=combined_lighting,
            finish=finish,
            specular_map=specular_map,
            is_floor=True,
            surface_mask=floor_mask
        )

        # 4. Crisp Anti-Aliased Edge Feathering Blend (3x3)
        alpha_mask = cv2.GaussianBlur(floor_mask.astype(np.float32), (3, 3), 0)[:, :, None]
        composite = material_lit * alpha_mask + room_bgr.astype(np.float32) * (1.0 - alpha_mask)

        # 5. Strict Foreground Re-Composition (Layer 4)
        if fg_alpha is not None:
            fg_a = fg_alpha[:, :, None] if fg_alpha.ndim == 2 else fg_alpha
            composite = composite * (1.0 - fg_a) + room_bgr.astype(np.float32) * fg_a

        return np.clip(composite, 0, 255).astype(np.uint8)

    def build_debug_montage(self, debug_stages_dict):
        """
        Arranges all 9 debug stages into a clean 3x3 grid montage with headers.
        """
        stage_keys = [
            ("1_original", "1. Original Room Photo"),
            ("2_raw_segformer", "2. Raw SegFormer Candidate"),
            ("3_surface_analysis", "3. Surface & Texture Analysis"),
            ("4_depth_map", "4. Monocular Depth Map"),
            ("5_floor_plane", "5. 3D RANSAC Ground Plane"),
            ("6_occlusion_mask", "6. Occlusion & Furniture Barrier"),
            ("7_refined_mask", "7. Final Refined Floor Mask"),
            ("8_warped_flooring", "8. Perspective Warped Material"),
            ("9_final_composite", "9. Final Physical Composite")
        ]

        # Find target dimension
        first_img = next(iter(debug_stages_dict.values()))
        th, tw = 360, 480

        panels = []
        for key, title in stage_keys:
            if key in debug_stages_dict and debug_stages_dict[key] is not None:
                img = debug_stages_dict[key]
                resized = cv2.resize(img, (tw, th))
            else:
                resized = np.zeros((th, tw, 3), dtype=np.uint8)

            # Add title banner
            banner = np.zeros((40, tw, 3), dtype=np.uint8)
            cv2.putText(banner, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            panel = np.vstack([banner, resized])
            panels.append(panel)

        # 3x3 Grid
        row1 = np.hstack(panels[0:3])
        row2 = np.hstack(panels[3:6])
        row3 = np.hstack(panels[6:9])
        montage = np.vstack([row1, row2, row3])

        return montage
