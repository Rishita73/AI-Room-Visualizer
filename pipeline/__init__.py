"""
Room Visualizer Pipeline Package
A hybrid multi-stage architectural visualizer combining semantic priors,
monocular 3D depth geometry, surface texture continuity, and photometric relighting
for both Floors and Walls.
"""

import numpy as np
from .segmentation import SemanticSegmenter
from .depth_engine import DepthGeometryEngine
from .surface_analyzer import SurfaceTextureAnalyzer
from .occlusion_detector import OcclusionDetector
from .mask_refiner import MaskRefiner
from .perspective_engine import PerspectiveEngine
from .lighting_engine import LightingEngine
from .compositor import VisualizerCompositor
from .wall_engine import WallEngine
from .palette_service import PaletteService
from .room_geometry import RoomGeometryEngine, fallback_geometry, room_metrics, wall_partition
from .tile_renderer import RoomPlanes, TileRenderer

class RoomVisualizerPipeline:
    """
    Unified 10-stage architectural visualizer orchestrator for floors and walls.
    """
    def __init__(self, seg_model=None, seg_processor=None, depth_model=None, depth_processor=None, device="cpu"):
        self.device = device
        self.segmenter = SemanticSegmenter(model=seg_model, processor=seg_processor, device=device)
        self.depth_engine = DepthGeometryEngine(model=depth_model, processor=depth_processor, device=device)
        self.surface_analyzer = SurfaceTextureAnalyzer()
        self.occlusion_detector = OcclusionDetector()
        self.mask_refiner = MaskRefiner()
        self.perspective_engine = PerspectiveEngine()
        self.lighting_engine = LightingEngine()
        self.compositor = VisualizerCompositor()
        self.wall_engine = WallEngine()
        self.palette_service = PaletteService()
        self.geometry_engine = RoomGeometryEngine()
        self.tile_renderer = TileRenderer()

    def process_room(self, image_bgr, tile_bgr=None, tile_config=None, wall_tile_bgr=None, wall_tile_config=None, generate_debug=False):
        """
        Executes the complete multi-stage pipeline on a room image.
        Supports simultaneous or independent Floor and Wall photorealistic surface synthesis.
        Returns:
          - 'clean_mask': Final refined boolean floor mask (H, W)
          - 'clean_wall_mask': Final refined boolean wall mask (H, W)
          - 'floor_quad': 4-corner perspective ground quad
          - 'wall_quads': List of 4-corner perspective wall quads
          - 'wall_planes': Partitioned physical wall planes
          - 'room_geometry': Camera, scale and room size in metres (see room_geometry.py)
          - 'room_metrics': Room size and areas in feet; empty when the photo can't be measured
          - 'depth_map': Monocular depth map
          - 'result_bgr': Composite result if floor or wall tile is provided
          - 'debug_stages': Dictionary of visual debug stage images
        """
        H, W = image_bgr.shape[:2]
        debug_stages = {}

        # Stage 1: Semantic Priors (SegFormer)
        seg_map, rough_floor, object_chance = self.segmenter.infer_semantic_map(image_bgr)
        if generate_debug:
            debug_stages["1_original"] = image_bgr.copy()
            debug_stages["2_raw_segformer"] = self.segmenter.visualize_mask(image_bgr, rough_floor)

        # Stage 2: Monocular 3D Depth
        depth_map = self.depth_engine.infer_depth(image_bgr)
        if generate_debug:
            debug_stages["4_depth_map"] = self.depth_engine.visualize_depth(depth_map)

        # Stage 3: Occlusion & Furniture Geometry Shielding (Strict Barrier)
        obstacle_mask = self.occlusion_detector.detect_obstacles(seg_map, depth_map, W, H)
        if generate_debug:
            debug_stages["6_occlusion_mask"] = self.occlusion_detector.visualize_obstacles(image_bgr, obstacle_mask)

        # Stage 4: Surface Continuity & Texture Analysis (Bounded by Obstacle Shield)
        surface_mask = self.surface_analyzer.analyze_floor_surface(image_bgr, rough_floor, depth_map, obstacle_mask)
        if generate_debug:
            debug_stages["3_surface_analysis"] = self.surface_analyzer.visualize_surface(image_bgr, surface_mask)

        # Stage 5: 3D Ground Plane Estimation
        ground_plane_info = self.depth_engine.fit_ground_plane(rough_floor, depth_map, W, H)
        if generate_debug:
            debug_stages["5_floor_plane"] = self.depth_engine.visualize_plane(image_bgr, ground_plane_info, rough_floor)

        # Stage 6: Multi-Signal Mask Fusion & Edge Refinement (Floor)
        final_floor_mask = self.mask_refiner.refine_mask(
            rough_floor=rough_floor,
            surface_mask=surface_mask,
            obstacle_mask=obstacle_mask,
            ground_plane_info=ground_plane_info,
            image_bgr=image_bgr,
            depth_map=depth_map,
            depth_engine=self.depth_engine
        )
        if generate_debug:
            debug_stages["7_refined_mask"] = self.mask_refiner.visualize_refined(image_bgr, final_floor_mask)

        # Stage 7: Perspective Ground Quad & Coordinated 3D Room-Box Geometry
        floor_quad = self.perspective_engine.compute_ground_quad(
            final_mask=final_floor_mask,
            ground_plane_info=ground_plane_info,
            W=W, H=H
        )

        # Stage 8: 3D Multi-Plane Wall Segmentation & Coordinated Room-Box Geometry
        clean_wall_mask = self.wall_engine.extract_wall_mask(seg_map, floor_mask=final_floor_mask, image_bgr=image_bgr, object_chance=object_chance)
        room_box = self.perspective_engine.compute_room_box_geometry(floor_quad, clean_wall_mask, W, H, depth_map=depth_map, floor_mask=final_floor_mask, seg_map=seg_map)
        wall_planes = self.wall_engine.partition_wall_planes(clean_wall_mask, depth_map, W, H, floor_quad=floor_quad, room_box=room_box)
        wall_quads = [p["quad"] for p in wall_planes] if wall_planes else [room_box["back_wall_quad"]]

        # Extract Guided Foreground Alpha Matte for Occluding Furniture, Openings & Decor
        fg_alpha = self.occlusion_detector.extract_foreground_matte(
            image_bgr=image_bgr,
            obstacle_mask=obstacle_mask,
            floor_mask=final_floor_mask,
            wall_mask=clean_wall_mask,
            seg_map=seg_map
        )

        # Real-world measurements: camera, scale, room size and areas
        room = None
        try:
            room = self.geometry_engine.measure(image_bgr, seg_map, depth_map, final_floor_mask, clean_wall_mask)
        except Exception as geo_err:
            print(f"Room measurement notice: {geo_err}")
        geometry = room["geometry"] if room else fallback_geometry(final_floor_mask)
        planes = RoomPlanes(geometry)

        # Determine target surfaces
        has_floor = (tile_bgr is not None and (tile_config or {}).get("target_surface", "floor") != "wall")
        w_tile = wall_tile_bgr if wall_tile_bgr is not None else (tile_bgr if (tile_config or {}).get("target_surface") == "wall" else None)
        w_cfg = wall_tile_config if wall_tile_config is not None else (tile_config if (tile_config or {}).get("target_surface") == "wall" else {})
        has_wall = (w_tile is not None and np.any(clean_wall_mask))

        # Surface Synthesis & Compositing
        result_bgr = None
        composite_canvas = image_bgr.copy()

        # Ambient light and contact shadows, taken from the original photo
        if has_floor or has_wall:
            lum_map = self.lighting_engine.compute_advanced_floor_shadows(
                room_bgr=image_bgr,
                floor_mask=final_floor_mask,
                seg_map=seg_map,
                obstacle_mask=obstacle_mask,
                wall_mask=clean_wall_mask
            )
            wall_lum_map = self.lighting_engine.compute_advanced_wall_shadows(
                room_bgr=image_bgr,
                wall_mask=clean_wall_mask,
                seg_map=seg_map,
                obstacle_mask=obstacle_mask,
                floor_mask=final_floor_mask,
                corner_x=room_box.get("corner_x") if room_box else None
            )

        # 1. Floor Surface Synthesis
        if has_floor:
            f_cfg = tile_config or {}
            f_shadow = f_cfg.get("shadow_strength", 0.55)
            f_finish = f_cfg.get("finish", "satin")
            warped_floor = self._draw_tiles(planes.floor, final_floor_mask, tile_bgr, f_cfg)
            if generate_debug:
                debug_stages["8_warped_flooring"] = warped_floor.copy()

            lighting_map = self.lighting_engine.extract_lighting_map(composite_canvas, final_floor_mask)
            specular_map = self.lighting_engine.extract_specular_map(composite_canvas, final_floor_mask)

            composite_canvas = self.compositor.composite(
                room_bgr=composite_canvas,
                warped_material=warped_floor,
                floor_mask=final_floor_mask,
                lighting_map=lighting_map,
                shadow_strength=f_shadow,
                finish=f_finish,
                fg_alpha=fg_alpha,
                specular_map=specular_map,
                luminance_map=lum_map
            )
            result_bgr = composite_canvas

        # 2. Wall Surface Synthesis
        if has_wall:
            w_shadow = w_cfg.get("shadow_strength", 0.55)
            w_finish = w_cfg.get("finish", "satin")
            which_wall = wall_partition(geometry, W, H)
            for index in range(3):
                p_mask = (clean_wall_mask > 0) & (which_wall == index)
                if not np.any(p_mask):
                    continue
                composite_canvas = self.wall_engine.apply_wall_material(
                    room_bgr=composite_canvas,
                    material=self._draw_tiles(planes.wall(index), p_mask, w_tile, w_cfg),
                    mask_bool=p_mask,
                    shadow_strength=w_shadow,
                    finish=w_finish,
                    fg_alpha=fg_alpha,
                    luminance_map=wall_lum_map
                )
            result_bgr = composite_canvas

        # 3. Wall-Floor Transition Strip (Skirting Board)
        if has_floor or has_wall:
            composite_canvas, skirting_mask = self.wall_engine.generate_skirting_strip(
                composite_canvas,
                floor_mask=final_floor_mask,
                wall_mask=clean_wall_mask,
                geometry=geometry,
                height_cm=10.0,
                material="mdf_dark_grey",
                luminance_map=lum_map,
                seg_map=seg_map,
                has_floor=has_floor
            )
            # Re-apply foreground alpha matte to strictly guarantee occluding furniture sits in front of skirting
            if fg_alpha is not None:
                fg_a = fg_alpha[:, :, None] if fg_alpha.ndim == 2 else fg_alpha
                composite_canvas = composite_canvas * (1.0 - fg_a) + image_bgr.astype(np.float32) * fg_a
                composite_canvas = np.clip(composite_canvas, 0, 255).astype(np.uint8)

            # Strict preservation invariant: If surface was not targeted, keep original pixels bit-exact
            if not has_floor and final_floor_mask is not None:
                composite_canvas[final_floor_mask] = image_bgr[final_floor_mask]
            if not has_wall and clean_wall_mask is not None:
                composite_canvas[clean_wall_mask] = image_bgr[clean_wall_mask]

            result_bgr = composite_canvas

        if generate_debug and result_bgr is not None:
            debug_stages["9_final_composite"] = result_bgr.copy()

        return {
            "seg_map": seg_map,
            "clean_mask": final_floor_mask,
            "clean_wall_mask": clean_wall_mask,
            "floor_quad": floor_quad,
            "room_box": room_box,
            "wall_quads": wall_quads,
            "wall_planes": wall_planes,
            "fg_alpha": fg_alpha,
            "room_geometry": geometry,
            "room_metrics": room_metrics(room),
            "depth_map": depth_map,
            "result_bgr": result_bgr,
            "debug_stages": debug_stages
        }

    def _draw_tiles(self, plane, mask, tile_bgr, cfg):
        return self.tile_renderer.render(
            plane, mask > 0, tile_bgr,
            size_mm=(cfg.get("tile_width_mm", 600.0), cfg.get("tile_height_mm", 600.0)),
            scale=cfg.get("scale", 1.0),
            pattern=cfg.get("pattern", "grid"),
            joint_mm=cfg.get("grout_width", 0),
            joint_bgr=cfg.get("grout_color", (200, 200, 200)),
            slab=bool(cfg.get("slab", False)),
        )
