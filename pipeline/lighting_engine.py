"""
Stage 9: Photometric Lighting & Shadow Preservation Engine
Decomposes original room illumination to extract ambient lighting, sunlight, and contact shadows.
"""

import cv2
import numpy as np

def _box_filter(im, r):
    return cv2.boxFilter(im, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter_mono(guide01, src01, r=16, eps=0.005):
    """
    Sub-pixel edge-preserving guided filter:
    Preserves true geometric light/shadow boundaries while removing high-frequency textures and tile seams.
    """
    g = guide01.astype(np.float32)
    p = src01.astype(np.float32)
    mean_I = _box_filter(g, r)
    mean_p = _box_filter(p, r)
    mean_Ip = _box_filter(g * p, r)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = _box_filter(g * g, r)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + float(eps))
    b = mean_p - a * mean_I
    mean_a = _box_filter(a, r)
    mean_b = _box_filter(b, r)
    return np.clip(mean_a * g + mean_b, 0.0, 1.0)


class LightingEngine:
    def __init__(self):
        pass

    def extract_high_fidelity_shading(self, room_bgr, surface_mask=None, r=16, eps=0.005):
        """
        Extracts normalized room shading from the LAB lightness channel (L) using an edge-preserving
        guided filter. Strips old surface patterns while preserving macro lighting gradients and shadow contours.
        """
        H, W = room_bgr.shape[:2]
        lab = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32) / 255.0
        guide = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

        L_smooth = guided_filter_mono(guide, L, r=r, eps=eps)
        if surface_mask is not None and np.any(surface_mask > 0):
            s_px = L_smooth[surface_mask > 0]
            p95 = float(np.percentile(s_px, 95))
            shading = np.clip(L_smooth / max(p95, 0.10), 0.10, 1.0)
        else:
            p95 = float(np.percentile(L_smooth, 95))
            shading = np.clip(L_smooth / max(p95, 0.10), 0.10, 1.0)

        return shading.astype(np.float32)

    def compute_advanced_floor_shadows(self, room_bgr, floor_mask, seg_map=None, obstacle_mask=None, wall_mask=None):
        """
        Computes physically realistic, photo-grounded shadow field for the floor:
        1. Intrinsic shading from original room photo (edge-preserving guided filter on L)
           - Dynamic light direction, natural penumbras, and real window gradients
        2. Tight, subtle physical contact crease (4-5px max) directly under obstacle bases
        3. Real architectural baseboard crease along the wall junction
        4. Deep bed cavity occlusion only when a real bed is semantically detected
        """
        H, W = room_bgr.shape[:2]
        fm = (floor_mask > 0) if floor_mask is not None else np.ones((H, W), dtype=bool)

        # 1. Authentic Intrinsic Shading from room photograph
        floor_shading = self.extract_high_fidelity_shading(room_bgr, fm, r=16, eps=0.005)
        shadow_mult = np.ones((H, W), dtype=np.float32)

        # 2. Tight Physical Contact Grounding: ONLY subtle 4-5px crease directly where objects meet the floor
        if obstacle_mask is not None and np.any(obstacle_mask > 0):
            obs_binary = (obstacle_mask > 0).astype(np.uint8)
            dist_obs = cv2.distanceTransform(1 - obs_binary, cv2.DIST_L2, 3)
            # Gentle crease falloff: 18% max attenuation at contact edge, fully restored within 5 pixels
            crease = np.clip(dist_obs / 5.0, 0.0, 1.0)
            contact_crease = 0.82 + 0.18 * (crease ** 1.5)
            shadow_mult = np.minimum(shadow_mult, contact_crease)

        # 3. Baseboard Crease AO along back wall junction
        if wall_mask is not None and np.any(wall_mask > 0):
            dist_wall = cv2.distanceTransform((~wall_mask).astype(np.uint8), cv2.DIST_L2, 3)
            base_crease = 0.85 + 0.15 * np.clip(dist_wall / 6.0, 0.0, 1.0)
            shadow_mult = np.minimum(shadow_mult, base_crease)

        # 4. Under-Bed Cavity Occlusion (ONLY if a true bed is semantically classified in seg_map == 7)
        if seg_map is not None:
            bed_mask = (seg_map == 7).astype(np.uint8)
            if np.any(bed_mask > 0):
                dist_bed = cv2.distanceTransform((1 - bed_mask).astype(np.uint8), cv2.DIST_L2, 5)
                bed_ao = 0.40 + 0.60 * (np.clip(dist_bed / 16.0, 0.0, 1.0) ** 0.8)
                shadow_mult = np.minimum(shadow_mult, bed_ao)

        total_floor_lighting = np.clip(floor_shading * shadow_mult, 0.05, 1.0)
        return total_floor_lighting.astype(np.float32)

    def compute_advanced_wall_shadows(self, room_bgr, wall_mask, seg_map=None, obstacle_mask=None, floor_mask=None, corner_x=None):
        """
        Computes physically realistic, photo-grounded shadow field for walls:
        1. Intrinsic shading from original room photo (edge-preserving guided filter on L)
        2. Architectural creases: ceiling seam, floor baseboard crease, vertical corner seam
        3. Hanging clothes / frame shadows only when semantically classified
        """
        H, W = room_bgr.shape[:2]
        wm = (wall_mask > 0) if wall_mask is not None else np.ones((H, W), dtype=bool)

        wall_shading = self.extract_high_fidelity_shading(room_bgr, wm, r=14, eps=0.005)
        shadow_mult = np.ones((H, W), dtype=np.float32)

        # Semantic casters if seg_map is present
        if seg_map is not None:
            clothes_mask = (seg_map == 92).astype(np.uint8)
            if np.any(clothes_mask > 0):
                M_c = np.float32([[1, 0, 2], [0, 1, 8]])
                sh_c = cv2.warpAffine(clothes_mask, M_c, (W, H))
                c_reg = (sh_c > 0) & (clothes_mask == 0) & wm
                c_blur = cv2.GaussianBlur(c_reg.astype(np.float32), (11, 11), 0)
                shadow_mult = np.minimum(shadow_mult, 1.0 - c_blur * 0.35)

            board_mask = np.isin(seg_map, [22, 100, 111, 127]).astype(np.uint8)
            if np.any(board_mask > 0):
                M_b = np.float32([[1, 0, 1], [0, 1, 6]])
                sh_b = cv2.warpAffine(board_mask, M_b, (W, H))
                b_reg = (sh_b > 0) & (board_mask == 0) & wm
                b_blur = cv2.GaussianBlur(b_reg.astype(np.float32), (9, 9), 0)
                shadow_mult = np.minimum(shadow_mult, 1.0 - b_blur * 0.25)

            # Ceiling Crease AO
            if np.any(seg_map == 5):
                ceil_dist = cv2.distanceTransform((seg_map != 5).astype(np.uint8), cv2.DIST_L2, 3)
                shadow_mult = np.minimum(shadow_mult, 0.85 + 0.15 * np.clip(ceil_dist / 8.0, 0.0, 1.0))

        # Architectural Baseboard Crease AO along bottom baseline meeting floor
        if floor_mask is not None and np.any(floor_mask > 0):
            base_dist = cv2.distanceTransform((~floor_mask).astype(np.uint8), cv2.DIST_L2, 3)
            shadow_mult = np.minimum(shadow_mult, 0.85 + 0.15 * np.clip(base_dist / 6.0, 0.0, 1.0))

        # Vertical Room Corner Crease AO at corner_x
        if corner_x is not None and 10 < corner_x < (W - 10):
            corner_band = np.ones((H, W), dtype=np.float32)
            cx = int(round(corner_x))
            for x in range(max(0, cx - 20), min(W, cx + 20)):
                d_c = abs(x - cx)
                corner_band[:, x] = 0.85 + 0.15 * min(1.0, d_c / 15.0)
            shadow_mult = np.minimum(shadow_mult, corner_band)

        total_wall_lighting = np.clip(wall_shading * shadow_mult, 0.05, 1.0)
        return total_wall_lighting.astype(np.float32)

    def extract_lighting_map(self, room_bgr, floor_mask):
        """
        Extracts the smooth, normalized room lighting multiplier across the floor or active surface.
        Uses large-kernel morphological opening and Gaussian blurring to strip out high-frequency
        textures, seams, and clutter while preserving natural window illumination and room shadows.
        """
        H, W = room_bgr.shape[:2]
        gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # Alternating morphological opening and closing to strip out old tile grout lines, borders, and textures
        k_open = max(15, (int(W * 0.025) | 1))
        open_elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        gray_co = cv2.morphologyEx(gray, cv2.MORPH_OPEN, open_elem)
        gray_co = cv2.morphologyEx(gray_co, cv2.MORPH_CLOSE, open_elem)

        # Wide Gaussian blur to capture pure ambient room light field
        blur_k = max(31, (int(W * 0.08) | 1))
        gray_blurred = cv2.GaussianBlur(gray_co.astype(np.float32), (blur_k, blur_k), 0)

        floor_px = gray_blurred[floor_mask > 0] if np.any(floor_mask > 0) else []
        if len(floor_px) > 0:
            white_pt = float(np.percentile(floor_px, 94))
            shadow_map = np.clip(gray_blurred / max(white_pt, 1.0), 0.0, 1.0)
            shadow_map = np.clip(0.68 * shadow_map + 0.32, 0.32, 1.0)
        else:
            shadow_map = np.ones((H, W), dtype=np.float32)

        return shadow_map

    def extract_specular_map(self, room_bgr, active_mask):
        """
        Extracts natural specular reflection highlights from windows and ambient light sources
        present on glossy/polished surfaces in the original room.
        Strips out all high-frequency tile patterns and grout lines so that only true
        macro light source sheens are captured.
        """
        H, W = room_bgr.shape[:2]
        gray_u8 = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Strip high-frequency tile seams and patterns
        k_seam = max(9, int(W * 0.02) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        co = cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, elem)
        co = cv2.morphologyEx(co, cv2.MORPH_CLOSE, elem)

        # 2. Smooth macro light field to capture window illumination zones without tile edges
        smooth_light = cv2.GaussianBlur(co.astype(np.float32), (0, 0), sigmaX=max(20.0, float(W) * 0.03))

        active_px = smooth_light[active_mask > 0] if np.any(active_mask > 0) else []
        if len(active_px) == 0:
            return np.zeros((H, W), dtype=np.float32)

        p80 = float(np.percentile(active_px, 80))
        p98 = max(float(np.percentile(active_px, 98)), p80 + 10.0)

        # 3. Specular sheen ramp from macro light field
        specular = np.clip((smooth_light - p80) / max(1.0, p98 - p80), 0.0, 1.0)
        specular = cv2.GaussianBlur(specular, (0, 0), sigmaX=max(10.0, float(W) * 0.015))
        specular[active_mask == 0] = 0.0

        return specular

    def extract_ambient_luminance(self, room_bgr, sigma=None):
        """
        Extracts smooth, normalized macro ambient luminance field from original room photo (0.0 to 1.0).
        Strips out all high-frequency tile designs, grout lines, seams, and patterns via
        alternating morphological opening & closing, followed by adaptive macro Gaussian blurring,
        while strictly preserving macro lighting gradients, window-light falloff, and room illumination.
        """
        H, W = room_bgr.shape[:2]
        gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Alternating morphological filter to erase both dark seams (grout) and bright patterns
        k_seam = max(9, int(W * 0.02) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        co = cv2.morphologyEx(gray, cv2.MORPH_OPEN, elem)
        co = cv2.morphologyEx(co, cv2.MORPH_CLOSE, elem)

        # 2. Adaptive wide Gaussian blur scaled to room geometry to capture pure ambient lighting field
        sigma_val = float(sigma) if (sigma is not None and sigma > 12.0) else max(25.0, float(W) * 0.035)
        luminance_map = cv2.GaussianBlur(co.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma_val)
        return luminance_map

    def extract_contact_shadow(self, room_bgr, sigma=None):
        """
        Extracts contact shadow intensity from original room photo while stripping out
        tile seams and high-frequency surface patterns from beneath furniture.
        """
        H, W = room_bgr.shape[:2]
        gray = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)

        # Close dark grout lines and seams inside shadow zones
        k_seam = max(9, int(W * 0.015) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, elem)

        sigma_val = float(sigma) if (sigma is not None and sigma > 6.0) else max(8.0, float(W) * 0.012)
        contact_shadow = cv2.GaussianBlur(closed.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma_val)
        return contact_shadow

    def extract_furniture_footprint(self, seg_map, surface_mask, is_wall=False, max_dist=12, obstacle_mask=None):
        """
        Identifies the physical contact-shadow footprint directly beneath/adjacent to objects
        (bed, boxes, footwear on floor; clothes, whiteboard on wall) within 5-12px of contact edge.
        Supports direct fallback to obstacle_mask or foreground alpha matte.
        """
        H, W = surface_mask.shape[:2]
        if is_wall:
            casters = np.isin(seg_map, [22, 92, 100, 111, 127]).astype(np.uint8) if seg_map is not None else np.zeros((H, W), dtype=np.uint8)
        else:
            casters = np.isin(seg_map, [7, 41, 115, 138, 142]).astype(np.uint8) if seg_map is not None else np.zeros((H, W), dtype=np.uint8)

        if not np.any(casters > 0) and obstacle_mask is not None and np.any(obstacle_mask > 0):
            casters = (obstacle_mask > 0).astype(np.uint8)

        if not np.any(casters > 0):
            return np.zeros((H, W), dtype=np.float32)

        dist = cv2.distanceTransform((1 - casters).astype(np.uint8), cv2.DIST_L2, 5)
        footprint_norm = np.clip(dist / float(max_dist), 0.0, 1.0)
        footprint_weight = (1.0 - footprint_norm) ** 1.5
        footprint_weight[surface_mask == 0] = 0.0
        footprint_weight[casters > 0] = 0.0
        return footprint_weight.astype(np.float32)


