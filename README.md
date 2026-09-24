# VisionRoom — AI Room & Tile Visualizer

<p align="center">
  <img src="assets/showcase_comparison_1.png" alt="VisionRoom Tile Visualizer - Before and After" width="100%">
</p>

<p align="center">
  <strong>Visualize floor and wall tiles inside real room photos with accurate perspective, realistic room lighting, and instant cost calculations.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/PyTorch-AI-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

---

## Overview

When planning a room renovation, flat tile samples never give a clear sense of how tiles will actually look in your space. Traditional visualizers often stretch textures unnaturally, draw over furniture legs, and erase the room's real lighting and shadows.

**VisionRoom** solves this by letting you upload any room photo, choose floor and wall tiles, and preview them with:
- **True Perspective**: Tiles shrink naturally toward the back of the room to match the room's depth.
- **Clean Furniture Edges**: Beds, couches, tables, chairs, and doors stay in front — tiles are placed neatly underneath and behind them.
- **Realistic Lighting**: Window light, corner shadows, and ambient room shading are kept intact so the visualization looks natural.
- **Accurate Cost & Box Estimates**: Automatically estimates room dimensions, subtracts furniture space, and calculates the exact number of tile boxes, grout, and adhesive needed.

<p align="center">
  <img src="assets/showcase_comparison_2.png" alt="Floor Tile Transformation" width="100%">
</p>

---

## Features

### 1. Dual Floor & Wall Visualization
- Visualize tiles on the **floor**, **walls**, or **both at the same time**.
- Choose from popular layout patterns:
  - Standard Grid
  - Staggered (Brick bond)
  - Herringbone & Double Herringbone
  - Chevron
  - Basketweave
  - Large Monolithic Slabs
- Adjust tile size, rotation angle (0° to 90°), grout width, grout color, and surface finish (Matte, Satin, Glossy).

### 2. Automatic Surface & Furniture Detection
- **Auto Surface Detection**: Detects floor and wall boundaries automatically from your uploaded photo.
- **Furniture Protection**: Recognizes furniture (sofas, tables, chairs, beds) and architectural elements (doors, windows, ceiling) so the new tiles never paint over them.
- **Natural Shadows**: Preserves real room lighting, window falloff, and subtle contact shadows along baseboards and under furniture.

### 3. Contractor-Style Material & Cost Calculator (BOQ)
- Estimates the room's net square footage (excluding space taken up by furniture and door openings).
- Select standard tile formats:
  - 600×600 mm (4 tiles/box = 15.5 sq.ft)
  - 300×600 mm (8 tiles/box = 15.5 sq.ft)
  - 800×800 mm (2 tiles/box = 13.8 sq.ft)
  - 600×1200 mm (2 tiles/box = 15.5 sq.ft)
  - 200×1200 mm planks (6 tiles/box = 15.5 sq.ft)
- Choose a wastage allowance (5% standard, 10% staggered, 15% diagonal/herringbone).
- Instantly view:
  - Total square footage required
  - Total boxes of tiles to order
  - Estimated adhesive bags and grout required
  - Material subtotal, installation estimate, GST (18%), and Grand Total

### 4. 60-30-10 Room Palette Matcher
- Analyzes the existing colors of permanent room fixtures (doors, cabinetry, trim, woodwork).
- Breaks the room down according to classic interior design principles:
  - **60% Dominant Base**: Main neutral room tone.
  - **30% Secondary Tone**: Furniture and architectural trim tone.
  - **10% Accent Tone**: Contrast and decor accents.
- Recommends coordinated tile styles that naturally complement your room.

### 5. Client Proposal / Quote PDF
- Export a branded proposal summary ready to print or save as a PDF.
- Shows before and after comparison images, tile details, box calculations, and a clear itemized price breakdown.

### 6. Google Drive Catalog Sync
- Link a shared Google Drive folder to sync new tile textures and photos straight into the catalog without touching the code.

---

## How It Works

Behind the scenes, VisionRoom processes room photos in a few clean steps:

1. **Surface Identification**: Uses a semantic segmentation model (SegFormer) to locate where the floor and walls are.
2. **Depth & Angle Estimation**: Uses a depth model (Depth-Anything-V2) to understand the room's 3D angle and perspective lines.
3. **Furniture Masking**: Detects objects in the room and generates a precise boundary mask so tiles sit behind furniture and decor.
4. **Perspective Warping**: Warps the tile pattern along the perspective vanishing lines so it flows naturally with the room.
5. **Lighting & Shadow Blending**: Extracts the natural light and shadow gradients from the original photo and applies them across the new tiles.
6. **Result**: The final realistic preview appears directly in the web interface.

---

## Getting Started

### Requirements
- Python 3.10 to 3.13
- A modern web browser (Chrome, Edge, Firefox, Safari)

### Quick Start (Windows)
Double-click the **`run.bat`** file in the root folder.

The script will automatically:
1. Create a local virtual environment (`venv`).
2. Install all required packages (PyTorch CPU, OpenCV, FastAPI, etc.).
3. Start the server and open **`http://localhost:8000`** in your browser.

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

   # Backend and image processing libraries
   pip install fastapi uvicorn transformers opencv-python pillow numpy scikit-learn
   ```

4. **Start the application**:
   ```bash
   python server.py
   ```

5. **Open in browser**:
   Navigate to **`http://localhost:8000`**.

---

## Optional: Google Drive Catalog Setup

If you want to sync tile textures directly from a shared Google Drive folder:
1. Place your Google Cloud OAuth client credentials JSON in the project root as `credentials.json`.
2. Run the authentication script once:
   ```bash
   python auth_drive.py
   ```
3. Sign in through the browser prompt. This saves a local `token.json` and enables catalog syncing.

---

## Project Structure

```text
buildsy_room_visualizer/
│
├── assets/                  # Tile textures, sample room images, and comparison showcases
├── images_templates/        # Pre-loaded room photos (living rooms, bedrooms, kitchens, bathrooms)
│
├── pipeline/                # Core visualizer logic
│   ├── segmentation.py      # Finds floor and wall surfaces
│   ├── depth_engine.py      # Analyzes room angles and depth
│   ├── occlusion_detector.py # Protects furniture and openings
│   ├── surface_analyzer.py  # Analyzes existing surface textures
│   ├── mask_refiner.py      # Sharpens edge boundaries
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
├── auth_drive.py            # Google Drive authorization script
├── run.bat                  # One-click Windows launch script
├── .gitignore               # Ignored files list
├── README.md                # Project guide and documentation
└── Floor_Detection_using_SAM_2_n1 (2).ipynb # Research and prototype notebook
```

---

## License

This project is licensed under the [MIT License](LICENSE).
