# VisionRoom — Room & Tile Visualizer

<p align="center">
  <img src="assets/showcase_preset_comparison.png" alt="VisionRoom Preset Room Transformation" width="100%">
</p>

<p align="center">
  <strong>Visualize floor and wall tiles inside preset templates and your own real-world room photos with accurate perspective, realistic room lighting, and instant cost calculations.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/PyTorch-Vision-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

---

## Overview

When planning a room makeover or buying tiles, small sample pieces never give you the full picture of how they'll actually look in your space. Traditional online visualizers often stretch flat textures across the floor like stickers, paint right over chair legs and beds, and completely wipe out the room's natural lighting and shadows.

**VisionRoom** solves this by letting you pick from curated room templates or simply take a photo of your own room and upload it. The app automatically places tiles in the room with:

- **Accurate Perspective**: Tiles naturally foreshorten and recede into the distance following the room's vanishing angle.
- **Clean Furniture Boundaries**: Couches, beds, table legs, doors, and hung decor stay in the front — tiles are tucked neatly underneath and behind them.
- **Natural Shadows & Ambient Light**: Keeps real window lighting, corner shading, and contact shadows under furniture so the room looks authentic.
- **Instant Cost & Tile Estimate**: Estimates the net square footage (deducting furniture footprints) and tells you exactly how many boxes of tiles, grout, and adhesive you need to buy.

---

## Visual Showcases

### 1. Curated Preset Room Template
*Testing with a preset catalog living room — transforming the original light marble into warm wooden plank flooring while preserving sofa edges, glass tables, and window sunlight:*

<p align="center">
  <img src="assets/showcase_preset_comparison.png" alt="Preset Room Showcase - Original vs Visualized" width="100%">
</p>

| Original Preset Room | Visualized Room (Wood Plank Flooring) |
| :---: | :---: |
| <img src="assets/preset_room_original.jpg" width="100%"> | <img src="assets/preset_room_visualized.jpg" width="100%"> |

---

### 2. Real-World Room Photos
*VisionRoom is specifically built to handle real-world, everyday room photos — including complex angles, clothes hung on walls, whiteboards, footwear on the floor, and uneven natural lighting:*

<p align="center">
  <img src="assets/showcase_real_comparison.png" alt="Real World Room Showcase - Original vs Visualized" width="100%">
</p>

| Original Real-World Photo | Visualized Room (Patterned Floor + Warm Wall Panels) |
| :---: | :---: |
| <img src="assets/real_room_original.jpg" width="100%"> | <img src="assets/real_room_visualized.jpg" width="100%"> |

*Notice how the hanging clothes, whiteboard, corner door, bed skirt, and floor items remain completely intact without any manual tracing or tile bleeding.*

---

## Features

### 1. Dual Floor & Wall Tile Remodeling
- Visualize tiles on the **floor**, on the **walls**, or on **both simultaneously**.
- Choose from standard layout patterns:
  - Standard Grid
  - Staggered (Brick bond)
  - Herringbone & Double Herringbone
  - Chevron
  - Basketweave
  - Large Monolithic Slabs
- Customize tile rotation (0° to 90°), tile size/scale, grout thickness, grout color, and surface finish (Matte, Satin, Glossy).

### 2. Automatic Surface & Furniture Detection
- **No Manual Tracing Required**: Automatically identifies floors and walls from any uploaded photo.
- **Protects Room Elements**: Keeps beds, sofas, tables, chairs, wall hangings, and doors in front of the new tiles.
- **Lighting Preservation**: Preserves original room shadows, sunlight falloff, and subtle contact creases along walls and furniture bases.

### 3. Built-In Tile & Cost Calculator (BOQ)
- Estimates the room's net square footage (automatically excluding furniture and door areas).
- Supports standard tile packaging formats:
  - 600×600 mm (4 tiles/box = 15.5 sq.ft)
  - 300×600 mm (8 tiles/box = 15.5 sq.ft)
  - 800×800 mm (2 tiles/box = 13.8 sq.ft)
  - 600×1200 mm (2 tiles/box = 15.5 sq.ft)
  - 200×1200 mm planks (6 tiles/box = 15.5 sq.ft)
- Choose your wastage percentage (5% standard, 10% staggered, 15% diagonal/herringbone).
- Provides instant estimates for:
  - Total square footage required
  - Total boxes to purchase
  - Bags of adhesive and grout required
  - Materials subtotal, installation estimate, GST (18%), and Grand Total

### 4. 60-30-10 Color Matcher
- Samples the colors of permanent room fixtures (woodwork, doors, furniture, decor).
- Applies the classic interior design rule:
  - **60% Dominant Color**: Neutral background / primary room tone.
  - **30% Secondary Color**: Woodwork and furniture tone.
  - **10% Accent Color**: Contrast and decorative highlights.
- Recommends matching tile packs that harmonize with the room's existing palette.

### 5. Printable Quote / Proposal PDF
- Exports a clean, client-ready proposal with before and after comparison images, tile specifications, box counts, and a complete itemized price breakdown.

### 6. Google Drive Tile Catalog Sync
- Connect a shared Google Drive folder to sync new tile textures directly into the visualizer catalog without touching any code.

---

## How It Works

1. **Surface Detection**: Uses an image segmentation model (SegFormer) to find floor and wall surfaces.
2. **Depth & Angle Calculation**: Uses a depth model (Depth-Anything-V2) to calculate the room's 3D angle and perspective lines.
3. **Object Masking**: Creates a clean edge mask around furniture, doors, and decor so tiles sit behind them.
4. **Perspective Warping**: Warps the tile pattern along the perspective vanishing lines of the room.
5. **Lighting & Shadow Blending**: Extracts room lighting and shadows from the original image and layers them over the new tiles.
6. **Result**: A clean, realistic transformation is displayed in the browser.

---

## Getting Started

### Requirements
- Python 3.10 to 3.13
- A modern web browser (Chrome, Edge, Firefox, Safari)

### Quick Start (Windows)
Double-click the **`run.bat`** file in the root folder.

The script will automatically:
1. Set up a local virtual environment (`venv`).
2. Install all required dependencies from `requirements.txt`.
3. Launch the server and open **`http://localhost:8000`** in your browser.

---

### Manual Setup (Windows, macOS, Linux)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Rishita73/Ai-Room-Visualizer.git
   cd Ai-Room-Visualizer
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   # CPU-optimized PyTorch
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

   # Install remaining dependencies
   pip install -r requirements.txt
   ```

4. **Start the application**:
   ```bash
   python server.py
   ```

5. **Open in your browser**:
   Go to **`http://localhost:8000`**.

---

## Optional: Google Drive Catalog Setup

If you want to sync tile textures directly from a shared Google Drive folder:
1. Place your Google Cloud OAuth credentials JSON in the root directory as `credentials.json`.
2. Run the authentication script once:
   ```bash
   python auth_drive.py
   ```
3. Sign in through the browser window. A `token.json` file will be generated, enabling catalog syncing.

---

## Project Structure

```text
buildsy_room_visualizer/
│
├── assets/                  # Tile textures, sample room images, and comparison showcases
│   ├── preset_room_original.jpg
│   ├── preset_room_visualized.jpg
│   ├── real_room_original.jpg
│   ├── real_room_visualized.jpg
│   ├── showcase_preset_comparison.png
│   └── showcase_real_comparison.png
│
├── images_templates/        # Pre-loaded room photos (living rooms, bedrooms, kitchens, bathrooms)
│
├── pipeline/                # Core visualizer logic
│   ├── segmentation.py      # Finds floor and wall surfaces
│   ├── depth_engine.py      # Analyzes room angles and depth
│   ├── occlusion_detector.py # Protects furniture and openings
│   ├── surface_analyzer.py  # Analyzes existing surface textures
│   ├── mask_refiner.py      # Refines surface boundaries
│   ├── perspective_engine.py# Warps tiles into correct perspective
│   ├── wall_engine.py       # Handles multi-wall perspectives and skirting
│   ├── lighting_engine.py   # Extracts room shadows and lighting
│   ├── compositor.py        # Blends tiles with lighting and finishes
│   ├── palette_service.py   # 60-30-10 color analysis
│   └── drive_sync.py        # Google Drive texture downloader
│
├── index.html               # Main visualizer interface
├── style.css                # UI styles and responsive layouts
├── app.js                   # Frontend controls, canvas, and interactions
├── server.py                # FastAPI web server
├── requirements.txt         # Project dependencies
├── auth_drive.py            # Google Drive authorization script
├── run.bat                  # One-click Windows launch script
├── .gitignore               # Ignored files list
├── README.md                # Project documentation
└── Floor_Detection_using_SAM_2_n1 (2).ipynb # Research and prototype notebook
```

---

## License

This project is licensed under the [MIT License](LICENSE).
