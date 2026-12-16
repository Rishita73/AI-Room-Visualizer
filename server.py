import os
import io
import re
import base64
import hashlib
import json
import secrets
import asyncio
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Annotated, Optional
import numpy as np
from PIL import Image
import cv2

# Suppress HuggingFace hub unauthenticated notice
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN_WARNING"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

# FastAPI Imports
from fastapi import BackgroundTasks, FastAPI, File, UploadFile, Form, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from pipeline.compositor import apply_pbr_finish
from pipeline.room_geometry import checked_geometry, fallback_geometry, wall_partition
from pipeline.tile_renderer import RoomPlanes, TileRenderer, checked_guide
from pipeline.palette_service import PaletteService
from traffic import RateLimit, RequestGate, ResultCache, WorkQueue, open_image

palette_service = PaletteService()

app = FastAPI(title="AI Room Visualizer API", version="2.1.0")

# Analysing a photo is the heavy step. One already uses every processor core, so running two at
# once only makes both customers wait twice as long: the rest wait their turn instead. Raise
# MAX_CONCURRENT_AI on a machine with a GPU or far more cores.
# Drawing tiles has its own queue, so trying out tiles stays quick while photos are being analysed.
ANALYSES_AT_ONCE = max(1, int(os.environ.get("MAX_CONCURRENT_AI", "1")))
analysis_queue = WorkQueue(ANALYSES_AT_ONCE, max_waiting=10, retry_after=8)
drawing_queue = WorkQueue(at_once=3, max_waiting=20, retry_after=3)
analysed_photos = ResultCache(max_items=100)

# Developer tools (the pipeline inspector and the screens dock) are for you, not for customers
DEV_TOOLS = os.environ.get("DEV_TOOLS", "").strip().lower() in ("1", "true", "yes")

MAX_ROOM_PHOTO_PX = 1280
MIN_ROOM_PHOTO_PX = 200


def _resize_if_oversized(pil_img: Image.Image, max_dim: int) -> Image.Image:
    """Downscales oversized pictures so the work stays fast and memory-safe."""
    w, h = pil_img.size
    if max(w, h) <= max_dim:
        return pil_img
    scale = max_dim / float(max(w, h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return pil_img.resize(new_size, Image.Resampling.LANCZOS)


def _open_room_photo(image_bytes: bytes) -> Image.Image:
    """Opens a room photo upright and at a safe size, and turns away ones no room can be seen in."""
    photo = open_image(image_bytes, fit=MAX_ROOM_PHOTO_PX)
    short, long = sorted(photo.size)
    if long > 4 * short:
        raise HTTPException(400, "This photo is too long and narrow. Please use a normal photo of the room.")
    if short < MIN_ROOM_PHOTO_PX:
        raise HTTPException(400, f"This photo is too small. Please use one at least {MIN_ROOM_PHOTO_PX} pixels on each side.")
    return _resize_if_oversized(photo.convert("RGB"), MAX_ROOM_PHOTO_PX)


def _open_mask(image_bytes: Optional[bytes], size: tuple, soft: bool = False) -> Optional[np.ndarray]:
    """A floor, wall or furniture outline sent back by the browser, at the photo's size. None if it wasn't sent."""
    if not image_bytes:
        return None
    outline = open_image(image_bytes, "room outline")
    has_alpha = "A" in outline.getbands() or "transparency" in outline.info
    outline = outline.convert("RGBA").getchannel("A") if has_alpha else outline.convert("L")
    if outline.size != size:
        outline = outline.resize(size, Image.Resampling.NEAREST)
    mask = np.array(outline)
    return mask if soft else np.where(mask > 10, 255, 0).astype(np.uint8)


async def _read_uploads(*uploads: Optional[UploadFile]) -> list:
    return [await upload.read() if upload is not None else None for upload in uploads]


# Websites that may use this API or show the visualizer inside their own pages
ALLOWED_ORIGINS = re.compile("|".join(
    [r"https://([a-z0-9-]+\.)*buildsy\.in", r"https?://(localhost|127\.0\.0\.1)(:\d+)?"]
    + [re.escape(o.strip().rstrip("/")) for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
))

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=ALLOWED_ORIGINS.pattern,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.add_middleware(
    RequestGate,
    page_headers={
        "Content-Security-Policy":
            "frame-ancestors 'self' https://buildsy.in https://*.buildsy.in http://localhost:* http://127.0.0.1:*"
    },
    allowed_origins=ALLOWED_ORIGINS,
)


@app.exception_handler(RequestValidationError)
async def explain_bad_input(request: Request, exc: RequestValidationError):
    error = exc.errors()[0]
    reason = error.get("ctx", {}).get("error")
    detail = str(reason) if isinstance(reason, ValueError) else f"{error['loc'][-1]}: {error['msg']}"
    return JSONResponse({"detail": detail}, status_code=422)


@app.exception_handler(Exception)
async def hide_internal_errors(request: Request, exc: Exception):
    # The full error still goes to the server log
    return JSONResponse({"detail": "Something went wrong on our side. Please try again."}, status_code=500)

# ============================================================
# Global variables for AI model
# ============================================================
MODEL_AVAILABLE = False
processor = None
seg_model = None
device = "cpu"

try:
    import torch
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    print("Loading SegFormer model (nvidia/segformer-b2-finetuned-ade-512-512)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512", local_files_only=True)
        seg_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512", local_files_only=True)
    except Exception:
        print("SegFormer not found in local cache, fetching from HuggingFace...")
        processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512")
        seg_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b2-finetuned-ade-512-512")

    seg_model.to(device)
    seg_model.eval()
    MODEL_AVAILABLE = True
    print(f"SegFormer loaded on {device.upper()}!")
except Exception as e:
    print(f"Warning: SegFormer unavailable. Simulation mode active. ({e})")
    MODEL_AVAILABLE = False


# ============================================================
# OPTIONAL: Monocular depth (Depth-Anything-V2-Small)
# ============================================================
DEPTH_AVAILABLE = False
depth_processor = None
depth_model = None
try:
    if MODEL_AVAILABLE:
        from transformers import AutoImageProcessor as _DepthAIP, AutoModelForDepthEstimation
        _DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"
        try:
            depth_processor = _DepthAIP.from_pretrained(_DEPTH_ID, local_files_only=True)
            depth_model = AutoModelForDepthEstimation.from_pretrained(_DEPTH_ID, local_files_only=True)
        except Exception:
            print("Depth-Anything-V2-Small not found in local cache, fetching from HuggingFace...")
            depth_processor = _DepthAIP.from_pretrained(_DEPTH_ID)
            depth_model = AutoModelForDepthEstimation.from_pretrained(_DEPTH_ID)
        depth_model.to(device)
        depth_model.eval()
        DEPTH_AVAILABLE = True
        print("Depth-Anything-V2-Small loaded — depth-assisted wall analysis active.")
except Exception as e:
    print(f"Depth model unavailable — classical wall-plane fallback active. ({e})")

# Initialize Hybrid Multi-Stage Architectural Pipeline
try:
    from pipeline import RoomVisualizerPipeline
    visualizer_pipeline = RoomVisualizerPipeline(
        seg_model=seg_model,
        seg_processor=processor,
        depth_model=depth_model,
        depth_processor=depth_processor,
        device=device
    )
    print("RoomVisualizerPipeline initialized successfully!")
except Exception as pipe_err:
    print(f"Pipeline init error: {pipe_err}")
    visualizer_pipeline = None


# ============================================================
# Core Utilities & Mathematical Helpers
# ============================================================

def mask_to_polygon(mask_u8: np.ndarray, epsilon_frac: float = 0.005) -> list:
    """Returns the simplified polygon boundary of the largest contour."""
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    largest = max(contours, key=cv2.contourArea)
    epsilon = epsilon_frac * cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, epsilon, True)
    pts = approx.squeeze()
    if pts.ndim == 2:
        return pts.tolist()
    return []


def mask_to_rgba_b64(mask_u8: np.ndarray) -> str:
    """Converts a mask to a base64 PNG data URL: white where the mask is set, see-through elsewhere."""
    h, w = mask_u8.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask_u8 > 0] = 255
    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def parse_grout_color(gc_str: str) -> tuple:
    """Parses hex color string into BGR tuple."""
    if not gc_str:
        return (210, 210, 210)
    try:
        s = gc_str.strip().lstrip("#")
        if len(s) == 6:
            r = int(s[0:2], 16)
            g = int(s[2:4], 16)
            b = int(s[4:6], 16)
            return (b, g, r)  # BGR
    except Exception:
        pass
    return (210, 210, 210)


tile_renderer = TileRenderer()


def _parse_json(text):
    """Optional JSON form field; None when missing or broken."""
    try:
        return json.loads(text) if text else None
    except (ValueError, RecursionError):
        return None


def _tile_size(width_mm, height_mm):
    """Tile size in mm, kept within what is sold."""
    return tuple(float(np.clip(v, 20.0, 3600.0)) if np.isfinite(v) and v > 0 else 600.0 for v in (width_mm, height_mm))


def _size_multiplier(slider):
    """The size slider sits at 0.18 for the tile's real size."""
    return float(np.clip((slider or 0.18) / 0.18, 0.4, 3.0))


def apply_floor_material(
    room_bgr: np.ndarray,
    material: np.ndarray,
    mask_u8: np.ndarray,
    shadow_strength: float = 0.55,
    finish: str = "satin",
    fg_alpha: np.ndarray = None,
    luminance_map: np.ndarray = None,
) -> np.ndarray:
    """Lights a floor material (already drawn in the room's perspective): contact AO, object footprint shadows, specular reflection, and lighting modulation to floor surface."""
    H, W = room_bgr.shape[:2]
    s_str = float(np.clip(shadow_strength, 0.0, 1.0))

    if not np.any(mask_u8 > 0):
        return room_bgr

    if mask_u8.shape[0] != H or mask_u8.shape[1] != W:
        mask_u8 = cv2.resize(mask_u8, (W, H), interpolation=cv2.INTER_NEAREST)

    warped = material

    # 2. Extract Room Macro Ambient Luminance Field (Stripping old tile seams & textures)
    if luminance_map is not None:
        lum_map = luminance_map
    else:
        gray_u8 = cv2.cvtColor(room_bgr, cv2.COLOR_BGR2GRAY)
        k_seam = max(9, int(W * 0.02) | 1)
        elem = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_seam, k_seam))
        co = cv2.morphologyEx(gray_u8, cv2.MORPH_OPEN, elem)
        co = cv2.morphologyEx(co, cv2.MORPH_CLOSE, elem)
        lum_map = cv2.GaussianBlur(co.astype(np.float32) / 255.0, (0, 0), sigmaX=max(25.0, float(W) * 0.035))

    eff_gamma = 1.10 * (0.20 + 1.45 * s_str)
    gain = np.clip(lum_map[:, :, None], 0.04, 1.0) ** eff_gamma
    material_lit = warped.astype(np.float32) * gain

    # Compute Contact AO from foreground objects only when luminance_map is not supplied
    if luminance_map is None and fg_alpha is not None and np.any(fg_alpha > 0.1):
        fg_binary = (fg_alpha > 0.2).astype(np.uint8)
        non_fg = (1 - fg_binary) * 255
        dist = cv2.distanceTransform(non_fg.astype(np.uint8), cv2.DIST_L2, 5)
        ao_norm = np.clip(dist / 5.0, 0.0, 1.0)
        ao_calc = 0.85 + 0.15 * (ao_norm ** 1.5)
        material_lit = material_lit * ao_calc[:, :, None]

    # 2b. Physically-Based Rendering (PBR) Finish Modulation
    material_lit = apply_pbr_finish(
        material_lit=material_lit,
        lighting_ref=lum_map,
        finish=finish,
        specular_map=None,
        is_floor=True,
        surface_mask=(mask_u8 > 0)
    )

    # 3. Crisp Anti-Aliased Edge Feathering Blend (3x3)
    alpha_mask = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (3, 3), 0)[:, :, None]
    final_comp = material_lit * alpha_mask + room_bgr.astype(np.float32) * (1.0 - alpha_mask)

    # 4. Strict Foreground Re-composition: Objects on top of tiles
    if fg_alpha is not None:
        fg_a = fg_alpha[:, :, None] if fg_alpha.ndim == 2 else fg_alpha
        if fg_a.shape[0] != H or fg_a.shape[1] != W:
            fg_a = cv2.resize(fg_a, (W, H))
            if fg_a.ndim == 2:
                fg_a = fg_a[:, :, None]
        final_comp = final_comp * (1.0 - fg_a) + room_bgr.astype(np.float32) * fg_a

    return np.clip(final_comp, 0, 255).astype(np.uint8)


# ============================================================
# ENDPOINT: /api/segment
# ============================================================
@app.post("/api/segment")
async def segment_room(request: Request, file: UploadFile = File(...)):
    image_bytes = await file.read()

    async def analyse():
        photo = await drawing_queue.run(request, _open_room_photo, image_bytes)
        return await analysis_queue.run(request, _analyse_photo, photo)

    # The same photo always gives the same answer, so preset rooms only need working out once
    body = await analysed_photos.get(hashlib.sha256(image_bytes).digest(), analyse)
    return Response(body, media_type="application/json")


def _analyse_photo(original_image: Image.Image) -> tuple:
    """Finds and measures the floor and walls. Returns (reply as JSON, whether it came from the real AI models)."""
    width, height = original_image.size
    room_bgr = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)

    room = None
    if MODEL_AVAILABLE and visualizer_pipeline is not None:
        try:
            room = visualizer_pipeline.process_room(image_bgr=room_bgr)
        except Exception as model_err:
            print(f"Model inference notice: {model_err}")

    if room is not None:
        floor_mask = room["clean_mask"]
        wall_mask = room["clean_wall_mask"]
        furniture = room["fg_alpha"]
        geometry, metrics = room["room_geometry"], room["room_metrics"]
    else:
        # Without the AI models: call the lower part of the photo floor and the rest wall
        floor_mask = np.zeros((height, width), dtype=bool)
        floor_mask[int(height * 0.55):] = True
        wall_mask = ~floor_mask
        furniture = np.zeros((height, width), dtype=np.float32)
        geometry, metrics = fallback_geometry(floor_mask), {}

    floor_mask_u8 = floor_mask.astype(np.uint8) * 255
    wall_mask_u8 = wall_mask.astype(np.uint8) * 255
    furniture_u8 = (np.clip(furniture, 0.0, 1.0) * 255.0).astype(np.uint8)

    reply = JSONResponse({
        "status": "success",
        "is_mock": room is None,
        "width": width,
        "height": height,
        "floor_polygon": mask_to_polygon(floor_mask_u8),
        "room_metrics": metrics,
        "room_geometry": geometry,
        # 60-30-10 Interior Palette Analysis & AI Tile Recommender
        "palette": palette_service.extract_room_palette(room_bgr=room_bgr, floor_mask=floor_mask_u8, wall_mask=wall_mask_u8),
        "floor_mask": mask_to_rgba_b64(floor_mask_u8),
        "floor_fg_mask": mask_to_rgba_b64(furniture_u8),
        "wall_mask": mask_to_rgba_b64(wall_mask_u8),
    })
    return reply.body, room is not None


# ============================================================
# ENDPOINT: /api/palette
# ============================================================
@app.post("/api/palette")
async def get_room_palette(
    request: Request,
    file: UploadFile = File(...),
    floor_mask: UploadFile = File(None),
    wall_mask: UploadFile = File(None)
):
    photo, floor_png, wall_png = await _read_uploads(file, floor_mask, wall_mask)

    def find_palette():
        room_pil = _open_room_photo(photo)
        return palette_service.extract_room_palette(
            room_bgr=cv2.cvtColor(np.array(room_pil), cv2.COLOR_RGB2BGR),
            floor_mask=_open_mask(floor_png, room_pil.size),
            wall_mask=_open_mask(wall_png, room_pil.size)
        )

    return JSONResponse(await drawing_queue.run(request, find_palette))


# ============================================================
# ENDPOINT: /api/visualize
# ============================================================
# What the layout controls may send. Wider than the sliders, but nothing that could break a render.
TileMm = Annotated[float, Form(ge=0, le=10000, allow_inf_nan=False)]
Scale = Annotated[float, Form(ge=0, le=10, allow_inf_nan=False)]
Degrees = Annotated[float, Form(ge=-3600, le=3600, allow_inf_nan=False)]
GroutMm = Annotated[int, Form(ge=0, le=50)]
Brightness = Annotated[float, Form(ge=0.1, le=3, allow_inf_nan=False)]
Strength = Annotated[float, Form(ge=0, le=1, allow_inf_nan=False)]
Word = Annotated[str, Form(max_length=40)]
JsonText = Annotated[Optional[str], Form(max_length=4000)]


@dataclass
class Covering:
    """One surface's tile and how the customer wants it laid."""
    tile: Optional[bytes]
    size_mm: tuple
    guide: Optional[str]
    scale: float
    rotation: float
    pattern: str
    grout_mm: int
    grout_color: str
    brightness: float
    shadow_strength: float
    finish: str
    slab: int

    def painter(self):
        """Returns a function that draws this tile on a plane of the room, inside a mask."""
        photo = _resize_if_oversized(open_image(self.tile, "tile picture", fit=2048).convert("RGB"), 2048)
        tile_bgr = cv2.cvtColor(np.array(photo), cv2.COLOR_RGB2BGR)
        guide = checked_guide(_parse_json(self.guide))

        def paint(plane, mask):
            return tile_renderer.render(
                plane, mask, tile_bgr,
                size_mm=_tile_size(*self.size_mm),
                scale=_size_multiplier(self.scale),
                pattern=self.pattern,
                rotation=self.rotation,
                joint_mm=self.grout_mm,
                joint_bgr=parse_grout_color(self.grout_color),
                brightness=self.brightness,
                slab=bool(self.slab),
                guide=guide,
            )
        return paint


@app.post("/api/visualize")
async def visualize_room(
    request:          Request,
    room:             UploadFile = File(...),
    floor_tile:       UploadFile = File(None),
    wall_tile:        UploadFile = File(None),
    floor_mask:       UploadFile = File(None),
    wall_mask:        UploadFile = File(None),
    floor_fg_mask:    UploadFile = File(None),
    room_geometry:    JsonText = None,
    floor_tile_wmm:   TileMm = 600.0,
    floor_tile_hmm:   TileMm = 600.0,
    floor_tile_guide: JsonText = None,
    floor_scale:      Scale = 0.18,
    floor_rotation:   Degrees = 0.0,
    floor_pattern:    Word = "grid",
    floor_grout_width: GroutMm = 0,
    floor_grout_color: Word = "#d2d2d2",
    floor_brightness: Brightness = 1.0,
    floor_shadow_strength: Strength = 0.55,
    floor_finish:     Word = "satin",
    floor_slab:       int = Form(0),
    wall_tile_wmm:    TileMm = 600.0,
    wall_tile_hmm:    TileMm = 600.0,
    wall_tile_guide:  JsonText = None,
    wall_scale:       Scale = 0.18,
    wall_rotation:    Degrees = 0.0,
    wall_pattern:     Word = "grid",
    wall_grout_width: GroutMm = 0,
    wall_grout_color: Word = "#d2d2d2",
    wall_brightness:  Brightness = 1.0,
    wall_shadow_strength: Strength = 0.55,
    wall_finish:      Word = "satin",
    wall_slab:        int = Form(0),
):
    photo, floor_png, wall_png, fg_png, floor_photo, wall_photo = await _read_uploads(
        room, floor_mask, wall_mask, floor_fg_mask, floor_tile, wall_tile)
    floor = Covering(floor_photo, (floor_tile_wmm, floor_tile_hmm), floor_tile_guide, floor_scale, floor_rotation,
                     floor_pattern, floor_grout_width, floor_grout_color, floor_brightness, floor_shadow_strength,
                     floor_finish, floor_slab)
    wall = Covering(wall_photo, (wall_tile_wmm, wall_tile_hmm), wall_tile_guide, wall_scale, wall_rotation,
                    wall_pattern, wall_grout_width, wall_grout_color, wall_brightness, wall_shadow_strength,
                    wall_finish, wall_slab)
    return await drawing_queue.run(request, _draw_room, photo, floor_png, wall_png, fg_png, room_geometry, floor, wall)


def _draw_room(photo, floor_png, wall_png, fg_png, room_geometry, floor: Covering, wall: Covering) -> JSONResponse:
    """Draws the chosen tiles into the room photo."""
    room_pil = _open_room_photo(photo)
    W, H = room_pil.size
    room_bgr = cv2.cvtColor(np.array(room_pil), cv2.COLOR_RGB2BGR)

    floor_mask_u8 = _open_mask(floor_png, (W, H))
    if floor_mask_u8 is None or not np.any(floor_mask_u8):
        floor_mask_u8 = np.zeros((H, W), dtype=np.uint8)
        pts = np.array([[0, int(H * 0.55)], [W, int(H * 0.55)], [W, H], [0, H]], dtype=np.int32)
        cv2.fillPoly(floor_mask_u8, [pts], 255)

    wall_mask_u8 = _open_mask(wall_png, (W, H))
    wm_np = None if wall_mask_u8 is None else (wall_mask_u8 > 0) & (floor_mask_u8 == 0)

    # Furniture and decor that stay in front of the tiles (soft edges)
    fg_u8 = _open_mask(fg_png, (W, H), soft=True)
    floor_fg_alpha = None if fg_u8 is None else fg_u8.astype(np.float32) / 255.0

    # Where the camera stood and how big the room is, as measured by /api/segment
    geometry = checked_geometry(_parse_json(room_geometry)) or fallback_geometry(floor_mask_u8 > 0)
    planes = RoomPlanes(geometry)

    composite = room_bgr.copy()

    # Extract Ambient Luminance & Advanced Directional / Contact Shadows for physically grounded realism
    lum_map = None
    wall_lum_map = None
    if visualizer_pipeline is not None:
        try:
            fg_obs = (floor_fg_alpha > 0.2) if floor_fg_alpha is not None else None
            lum_map = visualizer_pipeline.lighting_engine.compute_advanced_floor_shadows(
                room_bgr=room_bgr,
                floor_mask=floor_mask_u8 > 0,
                seg_map=None,
                obstacle_mask=fg_obs,
                wall_mask=wm_np
            )
            wall_lum_map = visualizer_pipeline.lighting_engine.compute_advanced_wall_shadows(
                room_bgr=room_bgr,
                wall_mask=wm_np,
                seg_map=None,
                obstacle_mask=fg_obs,
                floor_mask=floor_mask_u8 > 0,
                corner_x=None
            )
        except Exception as light_err:
            print(f"Lighting extraction notice: {light_err}")

    # Apply Floor Tiling
    if floor.tile:
        composite = apply_floor_material(
            composite, floor.painter()(planes.floor, floor_mask_u8 > 0), floor_mask_u8,
            shadow_strength=floor.shadow_strength,
            finish=floor.finish,
            fg_alpha=floor_fg_alpha,
            luminance_map=lum_map
        )

    # Apply Wall Tiling
    if wall.tile and visualizer_pipeline is not None:
        if wm_np is None:
            raise HTTPException(400, "The wall area is missing. Please load the room again.")
        paint_wall = wall.painter()
        which_wall = wall_partition(geometry, W, H)
        for index in range(3):
            p_mask = wm_np & (which_wall == index)
            if not np.any(p_mask):
                continue
            composite = visualizer_pipeline.wall_engine.apply_wall_material(
                composite, paint_wall(planes.wall(index), p_mask), p_mask,
                shadow_strength=wall.shadow_strength,
                finish=wall.finish,
                fg_alpha=floor_fg_alpha,
                luminance_map=wall_lum_map if wall_lum_map is not None else lum_map
            )

    # Apply Wall-Floor Transition Strip (Skirting Board)
    if visualizer_pipeline is not None and (floor.tile or wall.tile) and wm_np is not None and np.any(wm_np):
        try:
            lum_map = visualizer_pipeline.lighting_engine.extract_ambient_luminance(room_bgr)
            composite, _ = visualizer_pipeline.wall_engine.generate_skirting_strip(
                composite,
                floor_mask=floor_mask_u8,
                wall_mask=wm_np,
                geometry=geometry,
                height_cm=10.0,
                material="mdf_dark_grey",
                luminance_map=lum_map,
                has_floor=bool(floor.tile)
            )
            if floor_fg_alpha is not None:
                fg_a = floor_fg_alpha[:, :, None]
                composite = composite * (1.0 - fg_a) + room_bgr.astype(np.float32) * fg_a
                composite = np.clip(composite, 0, 255).astype(np.uint8)
        except Exception as skirt_err:
            print(f"Skirting strip application notice: {skirt_err}")

    result_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
    result_pil = Image.fromarray(result_rgb)
    buf = io.BytesIO()
    result_pil.save(buf, format="JPEG", quality=98, subsampling=0)
    b64 = base64.b64encode(buf.getvalue()).decode()

    return JSONResponse(content={
        "image": "data:image/jpeg;base64," + b64,
        "width": W,
        "height": H,
    })


# ============================================================
# ENDPOINT: /api/debug_pipeline (9-Stage Inspection Engine)
# ============================================================
async def debug_pipeline_endpoint(
    request: Request,
    room: UploadFile = File(...),
    tile: UploadFile = File(None),
):
    photo, tile_photo = await _read_uploads(room, tile)
    return await analysis_queue.run(request, _inspect_pipeline, photo, tile_photo)


if DEV_TOOLS:
    app.post("/api/debug_pipeline")(debug_pipeline_endpoint)


def _inspect_pipeline(photo, tile_photo) -> JSONResponse:
    if visualizer_pipeline is None:
        raise HTTPException(503, "The room analyser isn't available right now.")
    room_bgr = cv2.cvtColor(np.array(_open_room_photo(photo)), cv2.COLOR_RGB2BGR)

    if tile_photo:
        tile_bgr = cv2.cvtColor(np.array(open_image(tile_photo, "tile picture", fit=2048).convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        tile_bgr = np.full((600, 600, 3), (245, 245, 248), dtype=np.uint8)
        cv2.line(tile_bgr, (0, 80), (600, 520), (195, 198, 208), 2)
        cv2.line(tile_bgr, (600, 150), (0, 480), (210, 212, 222), 1)

    out = visualizer_pipeline.process_room(
        image_bgr=room_bgr,
        tile_bgr=tile_bgr,
        tile_config={"pattern": "grid", "finish": "satin", "shadow_strength": 0.55},
        generate_debug=True
    )

    stages_b64 = {}
    for key, img in out["debug_stages"].items():
        if img is not None:
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            stages_b64[key] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

    montage = visualizer_pipeline.compositor.build_debug_montage(out["debug_stages"])
    _, m_buf = cv2.imencode(".jpg", montage, [cv2.IMWRITE_JPEG_QUALITY, 95])
    montage_b64 = "data:image/jpeg;base64," + base64.b64encode(m_buf.tobytes()).decode()

    return JSONResponse({
        "status": "success",
        "montage": montage_b64,
        "stages": stages_b64,
        "floor_quad": out["floor_quad"]
    })


# ============================================================
# ENDPOINT: /api/catalog and /api/catalog/sync (Automated Drive Sync)
# ============================================================
_drive_sync_lock = threading.Lock()
_last_drive_sync = float("-inf")


@app.get("/api/catalog")
@app.get("/api/catalog/sync")
def drive_catalog():
    """The tiles already downloaded from Google Drive."""
    from pipeline.drive_sync import DriveCatalogSync
    tiles = DriveCatalogSync().scan_local_catalog()
    return JSONResponse({"status": "success", "count": len(tiles), "tiles": tiles})


@app.post("/api/catalog/sync")
def sync_drive_catalog():
    """Looks for new tiles on Google Drive: one check at a time, and at most one a minute."""
    global _last_drive_sync
    from pipeline.drive_sync import DriveCatalogSync
    syncer = DriveCatalogSync()
    tiles = syncer.scan_local_catalog()
    had = len(tiles)

    if not _drive_sync_lock.acquire(blocking=False):
        message = "A sync is already running. Please try again in a minute."
    else:
        try:
            if time.monotonic() - _last_drive_sync < 60:
                message = f"Google Drive was checked less than a minute ago. All {had} tiles are here."
            else:
                tiles = syncer.sync_catalog()
                _last_drive_sync = time.monotonic()
                added = len(tiles) - had
                message = (f"{added} new tile{'s' if added > 1 else ''} added from Google Drive." if added > 0
                           else f"No new tiles on Google Drive. All {len(tiles)} are already here.")
        except Exception as drive_err:
            print(f"[DriveSync] {type(drive_err).__name__}: {drive_err}")
            raise HTTPException(502, "Google Drive couldn't be reached, so new tiles may be missing. The ones already here still work.")
        finally:
            _drive_sync_lock.release()

    return JSONResponse({"status": "success", "count": len(tiles), "tiles": tiles, "message": message})


@app.get("/health")
async def health_check():
    """Health check endpoint for cloud load balancers and uptime monitors."""
    return {
        "status": "ok",
        "models_loaded": MODEL_AVAILABLE,
        "depth_loaded": DEPTH_AVAILABLE,
        "dev_tools": DEV_TOOLS,
        "device": device,
    }


# ============================================================
# ENDPOINT: /api/leads
# ============================================================
lead_limit = RateLimit(20, 600, "We've received several requests from you already. Please try again in a few minutes.")
LEADS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "leads", "quote_leads.jsonl")
_leads_file_lock = threading.Lock()


class LeadRequest(BaseModel):
    name: str
    phone: str
    email: Optional[str] = ""
    city: Optional[str] = ""
    surface_mode: Optional[str] = "floor"
    floor_tile: Optional[str] = ""
    wall_tile: Optional[str] = ""
    room_size: Optional[str] = ""
    net_sqft: Optional[float] = Field(0.0, ge=0, le=1e7, allow_inf_nan=False)
    total_boxes: Optional[int] = Field(0, ge=0, le=10**7)
    adhesive_bags: Optional[int] = Field(0, ge=0, le=10**7)
    estimated_total_inr: Optional[float] = Field(0.0, ge=0, le=1e11, allow_inf_nan=False)
    notes: Optional[str] = ""

    @field_validator("name", "phone", "email", "city", "surface_mode", "floor_tile", "wall_tile", "room_size", "notes")
    @classmethod
    def tidy(cls, text):
        return " ".join((text or "").split())[:500]

    @field_validator("name")
    @classmethod
    def has_name(cls, name):
        if not name:
            raise ValueError("Please enter your name.")
        return name

    @field_validator("phone")
    @classmethod
    def has_ten_digits(cls, phone):
        digits = re.sub(r"[^0-9]", "", phone)
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        elif len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        if len(digits) != 10:
            raise ValueError("Please enter a 10-digit phone number.")
        return digits

    @field_validator("email")
    @classmethod
    def looks_like_email(cls, email):
        if email and not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            raise ValueError("Please check your email address.")
        return email


@app.post("/api/leads")
async def submit_lead(request: Request, lead: LeadRequest, background: BackgroundTasks):
    """Saves a customer's quote request to leads/quote_leads.jsonl and optionally forwards it to a webhook."""
    lead_limit.check(request)
    now = datetime.now(timezone.utc)
    record = {
        "ref_id": f"REF-BSY-{now.year}-{secrets.randbelow(900000) + 100000}",
        "created_at": now.isoformat(),
        **lead.model_dump(),
    }
    await asyncio.to_thread(_save_lead, record)
    background.add_task(_forward_lead, record)  # after the customer has their answer
    return JSONResponse({"status": "success", "ref_id": record["ref_id"]}, background=background)


def _save_lead(record: dict):
    os.makedirs(os.path.dirname(LEADS_FILE), exist_ok=True)
    with _leads_file_lock, open(LEADS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _forward_lead(record: dict):
    webhook_url = os.environ.get("BUILDSY_LEAD_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    try:
        req = urllib.request.Request(
            webhook_url,
            data=json.dumps(record).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=4).close()
    except Exception as wh_err:
        print(f"[LeadWebhook] Forward notice: {wh_err}")


# ============================================================
# Static frontend mount
# ============================================================
# This project folder also holds credentials, tokens, customer leads and source code,
# so only the names listed here are served. Everything else returns 404.
PUBLIC_FRONTEND = {"index.html", "app.js", "quote.js", "style.css", "assets", "images_templates"}


class PublicFrontendFiles(StaticFiles):
    """Serves the website from the project folder, limited to PUBLIC_FRONTEND."""

    async def get_response(self, path, scope):
        # `path` is already normalised by StaticFiles ("." is the site root).
        top_level = path.split(os.sep, 1)[0]
        if path != "." and top_level not in PUBLIC_FRONTEND:
            raise HTTPException(status_code=404)
        response = await super().get_response(path, scope)
        if top_level not in ("assets", "images_templates"):
            # Browsers ask each time whether the page has changed, so an update reaches everyone at once
            response.headers["Cache-Control"] = "no-cache"
        return response


frontend_dir = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(frontend_dir, "index.html")):
    app.mount("/", PublicFrontendFiles(directory=frontend_dir, html=True), name="frontend")
else:
    @app.get("/")
    def read_root():
        return {"message": "AI Room Visualizer API v2.1 — Frontend not found."}

if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)  # passing "server:app" would load the AI models a second time
