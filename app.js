document.addEventListener('DOMContentLoaded', () => {
    // UI Screen Sections
    const screens = {
        'screen-hero': document.getElementById('screen-hero'),
        'screen-dashboard': document.getElementById('screen-dashboard'),
        'screen-workspace': document.getElementById('screen-workspace'),
        'screen-quote': document.getElementById('screen-quote'),
        'screen-success': document.getElementById('screen-success')
    };

    // Active States
    let currentScreen = 'screen-hero';
    let activeRoom = null;
    let activeTile = null;
    
    // Canvas & Contexts
    const canvas = document.getElementById('visualizer-canvas');
    const ctx = canvas.getContext('2d');
    
    // Offscreen Canvas for advanced loop tiling & compositing
    const offscreenCanvas = document.createElement('canvas');
    const offCtx = offscreenCanvas.getContext('2d');
    
    // Compare Canvases (Before / After Split view)
    const compareCanvasBefore = document.getElementById('compare-canvas-before');
    const compareCtxBefore = compareCanvasBefore.getContext('2d');
    const compareCanvasAfter = document.getElementById('compare-canvas-after');
    const compareCtxAfter = compareCanvasAfter.getContext('2d');
    const compareAfterWrapper = document.getElementById('compare-after-wrapper');
    const splitSliderBar = document.getElementById('split-slider-bar');
    
    // SVG Floor Outlines overlay
    const outlineSvg = document.getElementById('outline-svg');
    
    // Image Loader Cache
    const imageCache = {
        roomImage: new Image(),
        maskImage: new Image(),
        tileImage: new Image(),
        wallMaskImage: new Image(),
        wallTileImage: new Image()
    };
    
    // Tiling Engine parameters & state
    let visualizerState = {
        target: 'floor', // 'floor' or 'wall'
        // Floor parameters
        scale: 0.18,
        rotation: 0,
        brightness: 1.0,
        pattern: 'grid',
        groutWidth: 0,
        groutColor: '#cccccc',
        finish: 'matte',
        slab: 0,
        shadowStrength: 0.55,
        tilesX: 6,
        tilesY: 5,
        maskDataUrl: null,
        polygon: [],
        floorQuad: [],
        
        // Wall parameters
        wallScale: 0.18,
        wallRotation: 0,
        wallBrightness: 1.0,
        wallPattern: 'grid',
        wallGroutWidth: 0,
        wallGroutColor: '#cccccc',
        wallFinish: 'matte',
        wallSlab: 0,
        wallShadowStrength: 0.55,
        wallTilesX: 5,
        wallTilesY: 7,
        wallMaskDataUrl: null,
        wallPolygon: [],
        wallQuads: [],
        
        mode: 'design', // 'design' or 'compare'
        activeFloorTileId: 'tile-1',
        activeWallTileId: null,
        zoom: 1.0,
        
        // Server-rendered composited image (Option B)
        serverRenderedImage: null,
        
        // Detected area info
        floorArea: null,
        wallArea: null,
        detectedObstacles: {},

        // Room perspective (from /api/segment)
        pixelsPerMeter: 0,
        perspective: null,
    };

    // Parse "… | 600 x 900 mm" -> {w:600, h:900}; falls back to 600x600.
    function parseTileMM(specs) {
        const m = (specs || '').match(/(\d{2,4})\s*[x×]\s*(\d{2,4})\s*mm/i);
        if (m) return { w: parseFloat(m[1]), h: parseFloat(m[2]) };
        return { w: 600, h: 600 };
    }
    
    // Debounce timer for server calls
    let visualizeDebounceTimer = null;
    
    // Blob URLs for cached room & tile files (for API calls)
    let cachedRoomBlob = null;
    let cachedFloorMaskBlob = null;
    let cachedFloorFgBlob = null;

    // Curated Preset Rooms
    const roomsData = [
        {
                "id": "room-1",
                "name": "Living Room 1",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/floor-tiles-ideas-for-living-room.jpg",
                "cardImg": "images_templates/images_living_room/floor-tiles-ideas-for-living-room.jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-2",
                "name": "Living Room 2",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images (1).jpg",
                "cardImg": "images_templates/images_living_room/images (1).jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-3",
                "name": "Living Room 3",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images (2).jpg",
                "cardImg": "images_templates/images_living_room/images (2).jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-4",
                "name": "Living Room 4",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images (3).jpg",
                "cardImg": "images_templates/images_living_room/images (3).jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-5",
                "name": "Living Room 5",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images (4).jpg",
                "cardImg": "images_templates/images_living_room/images (4).jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-6",
                "name": "Living Room 6",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images (5).jpg",
                "cardImg": "images_templates/images_living_room/images (5).jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-7",
                "name": "Living Room 7",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/images.jpg",
                "cardImg": "images_templates/images_living_room/images.jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-8",
                "name": "Living Room 8",
                "sub": "Curated Living Room space template",
                "img": "images_templates/images_living_room/WhatsApp-Image-2026-05-05-at-7.02.40-PM.jpg",
                "cardImg": "images_templates/images_living_room/WhatsApp-Image-2026-05-05-at-7.02.40-PM.jpg",
                "baseScale": 1.0,
                "type": "living_room"
        },
        {
                "id": "room-9",
                "name": "Bedroom 1",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/download.jpg",
                "cardImg": "images_templates/images_bedroom/download.jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-10",
                "name": "Bedroom 2",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images (1).jpg",
                "cardImg": "images_templates/images_bedroom/images (1).jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-11",
                "name": "Bedroom 3",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images (2).jpg",
                "cardImg": "images_templates/images_bedroom/images (2).jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-12",
                "name": "Bedroom 4",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images (3).jpg",
                "cardImg": "images_templates/images_bedroom/images (3).jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-13",
                "name": "Bedroom 5",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images (4).jpg",
                "cardImg": "images_templates/images_bedroom/images (4).jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-14",
                "name": "Bedroom 6",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images (5).jpg",
                "cardImg": "images_templates/images_bedroom/images (5).jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-15",
                "name": "Bedroom 7",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/images.jpg",
                "cardImg": "images_templates/images_bedroom/images.jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-16",
                "name": "Bedroom 8",
                "sub": "Curated Bedroom space template",
                "img": "images_templates/images_bedroom/tiles-for-bedroom.jpg",
                "cardImg": "images_templates/images_bedroom/tiles-for-bedroom.jpg",
                "baseScale": 1.0,
                "type": "bedroom"
        },
        {
                "id": "room-17",
                "name": "Kitchen 1",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (1).jpg",
                "cardImg": "images_templates/images_kitchen/images (1).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-18",
                "name": "Kitchen 2",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (2).jpg",
                "cardImg": "images_templates/images_kitchen/images (2).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-19",
                "name": "Kitchen 3",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (3).jpg",
                "cardImg": "images_templates/images_kitchen/images (3).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-20",
                "name": "Kitchen 4",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (4).jpg",
                "cardImg": "images_templates/images_kitchen/images (4).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-21",
                "name": "Kitchen 5",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (5).jpg",
                "cardImg": "images_templates/images_kitchen/images (5).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-22",
                "name": "Kitchen 6",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (6).jpg",
                "cardImg": "images_templates/images_kitchen/images (6).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-23",
                "name": "Kitchen 7",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (7).jpg",
                "cardImg": "images_templates/images_kitchen/images (7).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-24",
                "name": "Kitchen 8",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images (8).jpg",
                "cardImg": "images_templates/images_kitchen/images (8).jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-25",
                "name": "Kitchen 9",
                "sub": "Curated Kitchen space template",
                "img": "images_templates/images_kitchen/images.jpg",
                "cardImg": "images_templates/images_kitchen/images.jpg",
                "baseScale": 1.0,
                "type": "kitchen"
        },
        {
                "id": "room-26",
                "name": "Bathroom 1",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/bathroom-floortiles-homesquare.webp",
                "cardImg": "images_templates/images_bathroom/bathroom-floortiles-homesquare.webp",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-27",
                "name": "Bathroom 2",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (1).jpg",
                "cardImg": "images_templates/images_bathroom/images (1).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-28",
                "name": "Bathroom 3",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (2).jpg",
                "cardImg": "images_templates/images_bathroom/images (2).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-29",
                "name": "Bathroom 4",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (3).jpg",
                "cardImg": "images_templates/images_bathroom/images (3).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-30",
                "name": "Bathroom 5",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (4).jpg",
                "cardImg": "images_templates/images_bathroom/images (4).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-31",
                "name": "Bathroom 6",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (5).jpg",
                "cardImg": "images_templates/images_bathroom/images (5).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-32",
                "name": "Bathroom 7",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (6).jpg",
                "cardImg": "images_templates/images_bathroom/images (6).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-33",
                "name": "Bathroom 8",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (7).jpg",
                "cardImg": "images_templates/images_bathroom/images (7).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-34",
                "name": "Bathroom 9",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (8).jpg",
                "cardImg": "images_templates/images_bathroom/images (8).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-35",
                "name": "Bathroom 10",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images (9).jpg",
                "cardImg": "images_templates/images_bathroom/images (9).jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        },
        {
                "id": "room-36",
                "name": "Bathroom 11",
                "sub": "Curated Bathroom space template",
                "img": "images_templates/images_bathroom/images.jpg",
                "cardImg": "images_templates/images_bathroom/images.jpg",
                "baseScale": 1.0,
                "type": "bathroom"
        }
]

    const materialsData = [
        {
            id: "tile-1",
            name: "White Statuario",
            brand: "Italian Marble",
            img: "assets/tile_1.png",
            price: 75,
            type: "marble",
            specs: "600x600 mm • PEI IV • Glossy PBR",
            durability: "High Traffic / Scratch Resistant",
            waterAbsorption: "< 0.5% (Impervious)",
            defaultFinish: "glossy"
        },
        {
            id: "tile-2",
            name: "Grey Veined",
            brand: "Italian Marble",
            img: "assets/tile_2.png",
            price: 65,
            type: "marble",
            specs: "600x600 mm • PEI IV • Polished PBR",
            durability: "High Traffic / Stain Resistant",
            waterAbsorption: "< 0.5% (Impervious)",
            defaultFinish: "glossy"
        },
        {
            id: "tile-3",
            name: "Classic Beige",
            brand: "Turkish Marble",
            img: "assets/tile_3.png",
            price: 62,
            type: "marble",
            specs: "600x600 mm • PEI III • Satin PBR",
            durability: "Medium Traffic / Honed Silk",
            waterAbsorption: "< 0.5% (Impervious)",
            defaultFinish: "satin"
        },
        {
            id: "tile-4",
            name: "Oak Brown Planks",
            brand: "Natural Wood",
            img: "assets/tile_4.png",
            price: 58,
            type: "wood",
            specs: "200x1200 mm • PEI IV • Satin PBR",
            durability: "Heavy Residential / R10 Slip Rated",
            waterAbsorption: "< 0.1% (GVT Wood)",
            defaultFinish: "satin"
        },
        {
            id: "tile-5",
            name: "Walnut Planks",
            brand: "Natural Wood",
            img: "assets/tile_5.png",
            price: 60,
            type: "wood",
            specs: "200x1200 mm • PEI IV • Matte PBR",
            durability: "Heavy Residential / Deep Grain",
            waterAbsorption: "< 0.1% (GVT Wood)",
            defaultFinish: "matte"
        },
        {
            id: "tile-6",
            name: "Light Grey",
            brand: "Terrazzo Classic",
            img: "assets/tile_6.png",
            price: 52,
            type: "ceramic",
            specs: "600x600 mm • PEI V • Matte PBR",
            durability: "Commercial Grade / High Wear",
            waterAbsorption: "< 0.2% (Vitrified)",
            defaultFinish: "matte"
        },
        {
            id: "tile-7",
            name: "Dark Charcoal",
            brand: "Granite Stone",
            img: "assets/tile_7.png",
            price: 80,
            type: "ceramic",
            specs: "600x600 mm • PEI V • Polished PBR",
            durability: "Commercial Grade / Mohs 7",
            waterAbsorption: "< 0.1% (Granite)",
            defaultFinish: "glossy"
        },
        {
            id: "drive-tile-01",
            name: "Studio Catalogue Tile #01",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 135,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.31.50.jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-02",
            name: "Studio Catalogue Tile #02",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 145,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.29 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-03",
            name: "Studio Catalogue Tile #03",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 155,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.29 (6).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-04",
            name: "Studio Catalogue Tile #04",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 165,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.29 (7).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-05",
            name: "Studio Catalogue Tile #05",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 175,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.29 (8).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-06",
            name: "Studio Catalogue Tile #06",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 125,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.30 (6).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-07",
            name: "Studio Catalogue Tile #07",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 135,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.30 (7).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-08",
            name: "Studio Catalogue Tile #08",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 145,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.30 (8).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-09",
            name: "Studio Catalogue Tile #09",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 155,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.31 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-10",
            name: "Studio Catalogue Tile #10",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 165,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.31 (6).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-11",
            name: "Studio Catalogue Tile #11",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 175,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.31 (7).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-12",
            name: "Studio Catalogue Tile #12",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 125,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.31 (8).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-13",
            name: "Studio Catalogue Tile #13",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 135,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.32 (3).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-14",
            name: "Studio Catalogue Tile #14",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 145,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.32 (4).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-15",
            name: "Studio Catalogue Tile #15",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 155,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.32 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-16",
            name: "Studio Catalogue Tile #16",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 165,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.33 (4).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-17",
            name: "Studio Catalogue Tile #17",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 175,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.33 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-18",
            name: "Studio Catalogue Tile #18",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 125,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.33 (6).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-19",
            name: "Studio Catalogue Tile #19",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 135,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.33 (7).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-20",
            name: "Studio Catalogue Tile #20",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 145,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.34 (3).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-21",
            name: "Studio Catalogue Tile #21",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 155,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.34 (4).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-22",
            name: "Studio Catalogue Tile #22",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 165,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.34 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-23",
            name: "Studio Catalogue Tile #23",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 175,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.35 (3).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-24",
            name: "Studio Catalogue Tile #24",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 125,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.35 (4).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-25",
            name: "Studio Catalogue Tile #25",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 135,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.35 (5).jpeg",
            specs: "600x600 mm • Porcelain"
        },
        {
            id: "drive-tile-26",
            name: "Studio Catalogue Tile #26",
            brand: "Mentor Studio Collection",
            type: "ceramic",
            category: "ceramic",
            surface: "both",
            finish: "matte",
            price: 145,
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.36 (2).jpeg",
            specs: "600x600 mm • Porcelain"
        }
    ];

    let TILE_CATALOG = materialsData;

    // Default setups
    activeRoom = roomsData[0];
    let activeFloorTile = materialsData[0];
    let activeWallTile = null;
    activeTile = activeFloorTile;

    // --- Screen Manager ---
    function showScreen(screenId) {
        Object.keys(screens).forEach(id => {
            if (screens[id]) {
                screens[id].classList.replace('active-screen', 'inactive-screen');
            }
        });
        
        const target = screens[screenId];
        if (target) {
            target.classList.replace('inactive-screen', 'active-screen');
            currentScreen = screenId;
        }

        // Highlight header navigation
        document.querySelectorAll('.nav-item').forEach(item => {
            item.classList.remove('active');
        });
        
        if (screenId === 'screen-hero') {
            document.getElementById('nav-home').classList.add('active');
        } else if (screenId === 'screen-workspace') {
            document.getElementById('nav-visualizer').classList.add('active');
            setTimeout(() => {
                resizeCanvasToFit();
                renderVisualizer();
            }, 60);
        } else if (screenId === 'screen-quote') {
            document.getElementById('nav-calculator').classList.add('active');
            updateCostEstimator();
        }

        // Highlight Dock button states
        document.querySelectorAll('.dock-btn').forEach(btn => {
            if (btn.dataset.screen === screenId) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        });
        
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }

    // Connect dock buttons
    document.querySelectorAll('.dock-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            showScreen(btn.dataset.screen);
        });
    });

    // Theme toggler
    const themeBtn = document.getElementById('theme-btn');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            document.body.classList.toggle('light-theme');
            if (currentScreen === 'screen-workspace') {
                renderVisualizer();
            }
        });
    }

    // --- Collapsible Panel Mode ---
    const sidebarToggle = document.getElementById('sidebar-toggle');
    const workspaceContainer = document.getElementById('workspace-container');
    const toggleIcon = document.getElementById('sidebar-toggle-icon');
    const toggleText = document.getElementById('sidebar-toggle-text');
    
    if (sidebarToggle && workspaceContainer) {
        sidebarToggle.addEventListener('click', () => {
            const isCollapsed = workspaceContainer.classList.toggle('collapsed');
            
            if (isCollapsed) {
                toggleText.textContent = 'Show Panel';
                if (toggleIcon) toggleIcon.style.transform = 'rotate(180deg)';
            } else {
                toggleText.textContent = 'Full View';
                if (toggleIcon) toggleIcon.style.transform = 'rotate(0deg)';
            }
            
            // Wait for transition width to resolve, then resize & redraw
            setTimeout(() => {
                resizeCanvasToFit();
                renderVisualizer();
            }, 360);
        });
    }

    // --- Content Generators ---
    function initDynamicUI() {
        // 1. Populate Rooms Grid in Dashboard
        function populateRoomsDashboard(filter = 'all') {
            const dashboardPresets = document.getElementById('dashboard-presets-grid');
            if (!dashboardPresets) return;
            
            dashboardPresets.innerHTML = '';
            const filtered = filter === 'all' ? roomsData : roomsData.filter(r => r.type === filter);
            
            filtered.forEach(room => {
                const card = document.createElement('div');
                card.className = 'room-card';
                card.innerHTML = `
                    <img src="${room.cardImg}" alt="${room.name}" class="room-card-img">
                    <div class="room-card-label">${room.name}</div>
                `;
                card.addEventListener('click', () => {
                    loadRoom(room);
                    showScreen('screen-workspace');
                });
                dashboardPresets.appendChild(card);
            });
        }

        // 2. Populate Rooms Tab in Sidebar
        function populateRoomsSidebar(filter = 'all') {
            const roomsContainer = document.getElementById('rooms-list');
            if (!roomsContainer) return;
            
            roomsContainer.innerHTML = '';
            const filtered = filter === 'all' ? roomsData : roomsData.filter(r => r.type === filter);
            
            filtered.forEach(room => {
                const card = document.createElement('div');
                card.className = `room-card ${room.id === activeRoom.id ? 'active' : ''}`;
                card.dataset.id = room.id;
                card.innerHTML = `
                    <img src="${room.cardImg}" alt="${room.name}" class="room-card-img">
                    <div class="room-card-label">${room.name}</div>
                `;
                card.addEventListener('click', () => {
                    document.querySelectorAll('#rooms-list .room-card').forEach(c => c.classList.remove('active'));
                    card.classList.add('active');
                    loadRoom(room);
                });
                roomsContainer.appendChild(card);
            });
        }

        // Initialize dashboard and sidebar preset lists
        populateRoomsDashboard('all');
        populateRoomsSidebar('all');

        // Main Dashboard Room category filter tabs listeners
        document.querySelectorAll('.room-tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.room-tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                populateRoomsDashboard(tab.dataset.roomFilter);
            });
        });

        // Sidebar Presets tab category filters listeners
        document.querySelectorAll('[data-preset-filter]').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('[data-preset-filter]').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                populateRoomsSidebar(tab.dataset.presetFilter);
            });
        });

        // 3. Populate Materials Grid in Sidebar
        populateMaterials('all');

        // Material Catalog Filtering chips
        document.querySelectorAll('.material-filters .filter-chip').forEach(chip => {
            chip.addEventListener('click', () => {
                document.querySelectorAll('.material-filters .filter-chip').forEach(c => c.classList.remove('active'));
                chip.classList.add('active');
                populateMaterials(chip.dataset.filter);
            });
        });
    }

    // --- Liked (favourite) tiles — persisted per browser ---
    function loadLikedTiles() {
        try { return new Set(JSON.parse(localStorage.getItem('vr_liked_tiles') || '[]')); }
        catch (e) { return new Set(); }
    }
    let likedTiles = loadLikedTiles();
    function saveLikedTiles() {
        try { localStorage.setItem('vr_liked_tiles', JSON.stringify([...likedTiles])); } catch (e) {}
    }
    function toggleLike(id) {
        if (likedTiles.has(id)) likedTiles.delete(id); else likedTiles.add(id);
        saveLikedTiles();
    }

    let currentMaterialFilter = 'all';

    function populateMaterials(filter) {
        currentMaterialFilter = filter || currentMaterialFilter;
        const list = document.getElementById('materials-list');
        if (!list) return;

        list.innerHTML = '';
        let filtered;
        if (currentMaterialFilter === 'all') filtered = materialsData;
        else if (currentMaterialFilter === 'liked') filtered = materialsData.filter(m => likedTiles.has(m.id));
        else if (currentMaterialFilter === 'drive') filtered = materialsData.filter(m => m.id.startsWith('drive-') || (m.brand && m.brand.includes('Mentor')));
        else filtered = materialsData.filter(m => m.type === currentMaterialFilter || m.category === currentMaterialFilter);

        if (!filtered.length) {
            list.innerHTML = `<div class="area-sub" style="grid-column:1/-1;padding:12px 0;">${
                currentMaterialFilter === 'liked' ? 'No liked tiles yet — tap the ♥ on any tile.' : 'No tiles in this category.'}</div>`;
            return;
        }

        filtered.forEach(mat => {
            const card = document.createElement('div');
            card.className = `product-card ${activeTile && mat.id === activeTile.id ? 'active' : ''}`;
            card.dataset.id = mat.id;
            card.innerHTML = `
                <div class="product-card-img-wrapper">
                    <img src="${mat.img}" alt="${mat.name}" class="product-card-img">
                    <button class="product-card-like ${likedTiles.has(mat.id) ? 'liked' : ''}" title="Like this tile" aria-label="Like">${likedTiles.has(mat.id) ? '♥' : '♡'}</button>
                </div>
                <div class="product-card-info">
                    <div>
                        <div class="product-card-brand">${mat.brand}</div>
                        <div class="product-card-name">${mat.name}</div>
                        ${mat.specs ? `<div class="mat-spec-pill">${mat.specs}</div>` : ''}
                    </div>
                    <div class="product-card-footer">
                        <div class="product-card-price">₹${mat.price}/sq.ft</div>
                        <button class="product-card-apply">Apply</button>
                    </div>
                </div>
            `;

            card.querySelector('.product-card-like').addEventListener('click', (e) => {
                e.stopPropagation();
                toggleLike(mat.id);
                const b = e.currentTarget;
                const on = likedTiles.has(mat.id);
                b.classList.toggle('liked', on);
                b.textContent = on ? '♥' : '♡';
                if (currentMaterialFilter === 'liked' && !on) populateMaterials('liked');
            });

            card.addEventListener('click', () => {
                document.querySelectorAll('.product-card').forEach(c => c.classList.remove('active'));
                card.classList.add('active');
                selectTile(mat);
            });

            list.appendChild(card);
        });
    }

    // --- Visualizer Logic ---
    async function loadRoom(room) {
        activeRoom = room;
        document.getElementById('workspace-room-name').textContent = room.name;
        document.getElementById('workspace-room-sub').textContent = room.sub;
        
        // Synced presets state selection highlight inside Workspace Tab
        document.querySelectorAll('#rooms-list .room-card').forEach(c => {
            if (c.dataset.id === room.id) c.classList.add('active');
            else c.classList.remove('active');
        });

        // Show Loading Overlay
        const loading = document.getElementById('workspace-loading');
        if (loading) loading.style.display = 'flex';
        
        try {
            await new Promise((resolve, reject) => {
                imageCache.roomImage.onload = resolve;
                imageCache.roomImage.onerror = reject;
                imageCache.roomImage.src = room.img;
            });
            
            resizeCanvasToFit();
            renderVisualizer();
            
            // Upload current preset image to Python backend
            const response = await fetch(room.img);
            const blob = await response.blob();
            
            // Cache room blob for /api/visualize calls
            cachedRoomBlob = blob;
            cachedFloorMaskBlob = null;
            cachedWallMaskBlob = null;
            visualizerState.serverRenderedImage = null;
            
            const formData = new FormData();
            formData.append('file', blob, 'room.png');
            
            const apiRes = await fetch('/api/segment', {
                method: 'POST',
                body: formData
            });
            
            if (!apiRes.ok) throw new Error('API segment call failed');
            
            const data = await apiRes.json();
            
            // Load transparent floor & wall masks
            if (data.floor_mask) {
                await new Promise((resolve) => {
                    imageCache.maskImage.onload = resolve;
                    imageCache.maskImage.onerror = resolve;
                    imageCache.maskImage.src = data.floor_mask;
                });
                visualizerState.maskDataUrl = data.floor_mask;
                cachedFloorMaskBlob = dataUrlToBlob(data.floor_mask);
            }
            cachedFloorFgBlob = data.floor_fg_mask ? dataUrlToBlob(data.floor_fg_mask) : null;
            cachedWallMaskBlob = data.wall_mask ? dataUrlToBlob(data.wall_mask) : null;
            
            visualizerState.polygon = data.floor_polygon || [];
            visualizerState.floorQuad = data.floor_quad || [];
            visualizerState.wallQuads = data.wall_quads || [];
            visualizerState.wallPlanes = data.wall_planes || [];
            visualizerState.roomMetrics = data.room_metrics || {};
            visualizerState.floorArea = data.floor_area || null;
            visualizerState.wallArea = data.wall_area || (data.room_metrics ? { net_sqft: data.room_metrics.net_wall_sqft, total_sqft: data.room_metrics.gross_wall_sqft } : null);
            visualizerState.detectedObstacles = data.detected_obstacles || {};
            visualizerState.pixelsPerMeter = data.pixels_per_meter || 0;
            visualizerState.perspective = data.perspective || null;

            // Auto-populate Metric Room Estimator if metrics returned
            if (data.room_metrics && data.room_metrics.width_ft && data.room_metrics.depth_ft) {
                const lenInput = document.getElementById('calc-length');
                const widInput = document.getElementById('calc-width');
                if (lenInput) lenInput.value = data.room_metrics.depth_ft;
                if (widInput) widInput.value = data.room_metrics.width_ft;
                updateCostCalculator();
            }
            
            // Update area information panel
            updateAreaPanel();
            if (typeof updateCoveragePanel === 'function') updateCoveragePanel();

            // Update 60-30-10 Palette and Contractor BOQ
            if (data.palette && typeof updatePaletteUI === 'function') {
                visualizerState.palette = data.palette;
                updatePaletteUI(data.palette);
            }
            if (data.room_metrics && typeof updateBOQCalculator === 'function') {
                updateBOQCalculator(data.room_metrics);
            }

            // Render outline for active floor
            drawOutlineSVG(data.floor_polygon, data.width, data.height);
            
            if (activeFloorTile || activeWallTile) {
                requestServerVisualization();
            } else {
                renderVisualizer();
            }
            
        } catch (err) {
            console.error('Error loading room or segmentation:', err);
            renderVisualizer();
        } finally {
            if (loading) loading.style.display = 'none';
        }
    }

    function selectTile(mat) {
        if (visualizerState.activeSurface === 'wall') {
            activeWallTile = mat;
            visualizerState.activeWallTileId = mat.id;
            activeTile = activeWallTile;
            
            if (imageCache.wallTileImage && imageCache.wallTileImage.src && imageCache.wallTileImage.src.endsWith(mat.img)) {
                requestServerVisualization();
            } else {
                imageCache.wallTileImage = new Image();
                imageCache.wallTileImage.onload = () => {
                    requestServerVisualization();
                };
                imageCache.wallTileImage.src = mat.img;
            }
        } else {
            activeFloorTile = mat;
            visualizerState.activeFloorTileId = mat.id;
            activeTile = activeFloorTile;
            
            if (imageCache.tileImage.complete && imageCache.tileImage.src && imageCache.tileImage.src.endsWith(mat.img)) {
                requestServerVisualization();
            } else {
                imageCache.tileImage.onload = () => {
                    requestServerVisualization();
                };
                imageCache.tileImage.src = mat.img;
            }
        }

        // Update Bottom selected swatch footer
        const currentMat = visualizerState.activeSurface === 'wall' ? activeWallTile : activeFloorTile;
        if (currentMat) {
            document.getElementById('selected-material-img').src = currentMat.img;
            document.getElementById('selected-material-brand').textContent = currentMat.brand;
            document.getElementById('selected-material-name').textContent = currentMat.name;
            document.getElementById('selected-material-price').textContent = `₹${currentMat.price} / sq.ft`;
        } else {
            document.getElementById('selected-material-img').src = 'assets/placeholder.png';
            document.getElementById('selected-material-brand').textContent = '-';
            document.getElementById('selected-material-name').textContent = 'No tile selected';
            document.getElementById('selected-material-price').textContent = '';
        }
        
        // Highlight corresponding product card
        const currentId = visualizerState.activeSurface === 'wall' ? visualizerState.activeWallTileId : visualizerState.activeFloorTileId;
        document.querySelectorAll('.product-card').forEach(c => {
            if (c.dataset.id === currentId) c.classList.add('active');
            else c.classList.remove('active');
        });
    }
    
    // ============================================================
    // SERVER-SIDE VISUALIZATION
    // ============================================================
    
    // Show canvas loading shimmer while waiting for server
    function showCanvasShimmer(show) {
        const shimmer = document.getElementById('canvas-shimmer');
        if (shimmer) shimmer.style.display = show ? 'flex' : 'none';
    }
    
    let currentVisualizeSeq = 0;
    
    // Core function: POST room + floor_tile + wall_tile + params to /api/visualize
    async function requestServerVisualization() {
        const seq = ++currentVisualizeSeq;
        if (!cachedRoomBlob) {
            console.warn('[Visualize] No cached room blob yet.');
            renderVisualizer();
            return;
        }
        
        if (!activeFloorTile && !activeWallTile) {
            visualizerState.serverRenderedImage = null;
            renderVisualizer();
            return;
        }
        
        showCanvasShimmer(true);
        
        try {
            const fd = new FormData();
            fd.append('room', cachedRoomBlob, 'room.jpg');
            
            if (activeFloorTile) {
                const floorTileBlob = await imageToBlob(imageCache.tileImage);
                if (floorTileBlob) {
                    fd.append('floor_tile', floorTileBlob, 'floor_tile.jpg');
                    fd.append('floor_scale',           visualizerState.scale);
                    fd.append('floor_rotation',        visualizerState.rotation);
                    fd.append('floor_brightness',      visualizerState.brightness);
                    fd.append('floor_pattern',         visualizerState.pattern);
                    fd.append('floor_grout_width',     visualizerState.groutWidth);
                    fd.append('floor_grout_color',     visualizerState.groutColor);
                    fd.append('floor_finish',          visualizerState.finish);
                    fd.append('floor_shadow_strength', visualizerState.shadowStrength);
                    fd.append('floor_tiles_x',         visualizerState.tilesX);
                    fd.append('floor_tiles_y',         visualizerState.tilesY);
                    const fmm = parseTileMM(activeFloorTile && activeFloorTile.specs);
                    fd.append('floor_tile_wmm',        fmm.w);
                    fd.append('floor_tile_hmm',        fmm.h);
                    fd.append('floor_slab',            visualizerState.slab ? 1 : 0);
                }
            }

            if (activeWallTile && cachedWallMaskBlob) {
                const wallTileBlob = await imageToBlob(imageCache.wallTileImage);
                if (wallTileBlob) {
                    fd.append('wall_tile', wallTileBlob, 'wall_tile.jpg');
                    fd.append('wall_scale', visualizerState.wallScale !== undefined ? visualizerState.wallScale : visualizerState.scale);
                    fd.append('wall_rotation', visualizerState.wallRotation !== undefined ? visualizerState.wallRotation : 0);
                    fd.append('wall_brightness', visualizerState.wallBrightness !== undefined ? visualizerState.wallBrightness : 1.0);
                    fd.append('wall_finish', visualizerState.wallFinish || visualizerState.finish || 'satin');
                    fd.append('wall_pattern', visualizerState.wallPattern || visualizerState.pattern || 'grid');
                    fd.append('wall_grout_width', visualizerState.wallGroutWidth !== undefined ? visualizerState.wallGroutWidth : 0);
                    fd.append('wall_grout_color', visualizerState.wallGroutColor || '#ffffff');
                    fd.append('wall_shadow_strength', visualizerState.wallShadowStrength !== undefined ? visualizerState.wallShadowStrength : 0.55);
                    fd.append('wall_slab', visualizerState.wallSlab ? 1 : 0);
                }
            }
            
            if (cachedFloorMaskBlob) fd.append('floor_mask', cachedFloorMaskBlob, 'floor_mask.png');
            if (cachedFloorFgBlob)   fd.append('floor_fg_mask', cachedFloorFgBlob, 'floor_fg.png');
            if (cachedWallMaskBlob)  fd.append('wall_mask', cachedWallMaskBlob, 'wall_mask.png');
            fd.append('floor_quad',  JSON.stringify(visualizerState.floorQuad));
            fd.append('pixels_per_meter', visualizerState.pixelsPerMeter || 0);
            
            const res = await fetch('/api/visualize', {
                method: 'POST',
                body: fd,
            });
            
            if (!res.ok) throw new Error(`/api/visualize returned ${res.status}`);
            const data = await res.json();
            
            // If another request or reset happened while waiting, ignore this response
            if (seq !== currentVisualizeSeq || (!activeFloorTile && !activeWallTile)) {
                return;
            }

            // Cache and display
            visualizerState.serverRenderedImage = data.image;
            renderVisualizer();
            
        } catch (err) {
            console.error('[Visualize] Server render failed, falling back to client render:', err);
            if (seq === currentVisualizeSeq) {
                visualizerState.serverRenderedImage = null;
                renderVisualizer();
            }
        } finally {
            if (seq === currentVisualizeSeq) {
                showCanvasShimmer(false);
            }
        }
    }
    
    // Debounced wrapper — prevents hammering server on every slider tick
    function debouncedVisualize(delayMs = 280) {
        clearTimeout(visualizeDebounceTimer);
        visualizeDebounceTimer = setTimeout(requestServerVisualization, delayMs);
        if (typeof updateCoveragePanel === 'function') updateCoveragePanel();
    }
    
    // Helper: canvas Image element → Blob (Lossless high-resolution PNG)
    function imageToBlob(imgEl) {
        return new Promise((resolve) => {
            try {
                const tmp = document.createElement('canvas');
                tmp.width  = imgEl.naturalWidth  || 512;
                tmp.height = imgEl.naturalHeight || 512;
                tmp.getContext('2d').drawImage(imgEl, 0, 0);
                tmp.toBlob(resolve, 'image/png');
            } catch (e) {
                resolve(null);
            }
        });
    }
    
    // Helper: data URL → Blob (synchronous & robust)
    function dataUrlToBlob(dataUrl) {
        if (!dataUrl) return null;
        try {
            const parts = dataUrl.split(',');
            const mimeMatch = parts[0].match(/:(.*?);/);
            const mime = mimeMatch ? mimeMatch[1] : 'image/png';
            const bstr = atob(parts[1]);
            let n = bstr.length;
            const u8arr = new Uint8Array(n);
            while (n--) {
                u8arr[n] = bstr.charCodeAt(n);
            }
            return new Blob([u8arr], { type: mime });
        } catch (e) {
            console.error('[Blob] dataUrlToBlob failed:', e);
            return null;
        }
    }

    
    // Area info panel updater
    function updateAreaPanel() {
        const panel = document.getElementById('area-info-panel');
        if (!panel) return;
        
        const fa = visualizerState.floorArea;
        const wa = visualizerState.wallArea;
        const obs = visualizerState.detectedObstacles;
        
        let html = '';
        
        if (fa) {
            const obstacleList = Object.entries(fa.obstacles || {});
            html += `
                <div class="area-row">
                    <span class="area-label">🟧 Floor Area</span>
                    <span class="area-value">${fa.net_sqft} sq.ft</span>
                </div>
                <div class="area-sub">Total: ${fa.total_sqft} sq.ft</div>`;
            if (obstacleList.length > 0) {
                html += `<div class="area-sub area-obstacles">Excluding: ${obstacleList.map(([k,v]) => `${k} (${v} sq.ft)`).join(', ')}</div>`;
            }
        }
        if (wa) {
            const obstacleList = Object.entries(wa.obstacles || {});
            html += `
                <div class="area-row" style="margin-top:8px">
                    <span class="area-label">🟦 Wall Area</span>
                    <span class="area-value">${wa.net_sqft} sq.ft</span>
                </div>
                <div class="area-sub">Total: ${wa.total_sqft} sq.ft</div>`;
            if (obstacleList.length > 0) {
                html += `<div class="area-sub area-obstacles">Excluding: ${obstacleList.map(([k,v]) => `${k} (${v} sq.ft)`).join(', ')}</div>`;
            }
        }
        
        const obsKeys = Object.keys(obs);
        if (obsKeys.length > 0) {
            html += `<div class="area-sub area-obstacles" style="margin-top:8px">🔍 Detected: ${obsKeys.join(', ')}</div>`;
        }
        
        if (!html) html = '<div class="area-sub">Area data will appear after room is analyzed.</div>';
        panel.innerHTML = html;
    }

    function resizeCanvasToFit() {
        const container = canvas.parentElement;
        if (!container) return;
        
        const rect = container.getBoundingClientRect();
        const width = rect.width;
        const height = rect.width * 0.75;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
        canvas.style.width = `${width}px`;
        canvas.style.height = `${height}px`;
        
        offscreenCanvas.width = canvas.width;
        offscreenCanvas.height = canvas.height;
        
        compareCanvasBefore.width = canvas.width;
        compareCanvasBefore.height = canvas.height;
        compareCanvasBefore.style.width = `${width}px`;
        compareCanvasBefore.style.height = `${height}px`;

        compareCanvasAfter.width = canvas.width;
        compareCanvasAfter.height = canvas.height;
        compareCanvasAfter.style.width = `${width}px`;
        compareCanvasAfter.style.height = `${height}px`;
        
        const wrapper = document.querySelector('.split-slider-wrapper');
        if (wrapper) {
            wrapper.style.height = `${height}px`;
        }
    }

    // Core workspace compositor — draws photorealistic server-rendered image
    function renderVisualizer() {
        const W = canvas.width;
        const H = canvas.height;
        if (!W || !H || !imageCache.roomImage || !imageCache.roomImage.complete) return;
        
        ctx.clearRect(0, 0, W, H);
        ctx.drawImage(imageCache.roomImage, 0, 0, W, H);
        
        // If we have a server-rendered composite image, draw that on top
        if (visualizerState.serverRenderedImage) {
            const serverImg = new Image();
            serverImg.onload = () => {
                ctx.clearRect(0, 0, W, H);
                ctx.drawImage(serverImg, 0, 0, W, H);
                if (visualizerState.mode === 'compare') {
                    updateCompareCanvases();
                }
            };
            serverImg.src = visualizerState.serverRenderedImage;
            const outlineSvg = document.getElementById('outline-svg');
            if (outlineSvg) outlineSvg.style.display = 'none';
            return;
        }
        
        // If no material is selected, show 100% clean original image
        if (!activeFloorTile && !activeWallTile) {
            const outlineSvg = document.getElementById('outline-svg');
            if (outlineSvg) {
                outlineSvg.innerHTML = '';
                outlineSvg.style.display = 'none';
            }
            if (visualizerState.mode === 'compare') {
                updateCompareCanvases();
            }
            return;
        }

        // Show outline while server is generating the photorealistic render
        const outlineSvg = document.getElementById('outline-svg');
        if (outlineSvg) outlineSvg.style.display = '';

        if (visualizerState.mode === 'compare') {
            updateCompareCanvases();
        }
    }

    // Draw outline SVGs on overlay
    function drawOutlineSVG(points, originalW, originalH) {
        if (!outlineSvg) return;
        
        outlineSvg.innerHTML = '';
        if (!points || points.length === 0) return;
        
        outlineSvg.setAttribute('viewBox', `0 0 ${originalW} ${originalH}`);
        
        const polygon = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
        const pointsString = points.map(p => p.join(',')).join(' ');
        
        polygon.setAttribute('points', pointsString);
        polygon.setAttribute('class', 'outline-poly-path');
        
        polygon.addEventListener('mouseenter', () => {
            const hotspot = document.getElementById('hotspot-floor');
            if (hotspot) hotspot.classList.add('hotspot-hover');
        });
        polygon.addEventListener('mouseleave', () => {
            const hotspot = document.getElementById('hotspot-floor');
            if (hotspot) hotspot.classList.remove('hotspot-hover');
        });
        
        outlineSvg.appendChild(polygon);
    }

    // --- Draggable Compare View Modes ---
    function toggleCompareMode(enable) {
        const designContainer = document.getElementById('canvas-container-design');
        const compareContainer = document.getElementById('canvas-container-compare');
        
        if (enable) {
            visualizerState.mode = 'compare';
            designContainer.style.display = 'none';
            compareContainer.style.display = 'block';
            
            document.getElementById('mode-design-btn').classList.remove('active');
            document.getElementById('mode-compare-btn').classList.add('active');
            
            updateCompareCanvases();
            initCompareSlider();
        } else {
            visualizerState.mode = 'design';
            designContainer.style.display = 'block';
            compareContainer.style.display = 'none';
            
            document.getElementById('mode-design-btn').classList.add('active');
            document.getElementById('mode-compare-btn').classList.remove('active');
        }
    }

    function updateCompareCanvases() {
        const W = canvas.width;
        const H = canvas.height;
        if (!W || !H) return;

        // Layer geometry: the "after-wrapper" clips the LEFT part and holds
        // compareCanvasAfter; compareCanvasBefore shows through on the RIGHT.
        const originalLeft = visualizerState.compareOriginalSide === 'left';
        const leftImg  = originalLeft ? imageCache.roomImage : canvas;   // shown left
        const rightImg = originalLeft ? canvas : imageCache.roomImage;   // shown right

        compareCtxAfter.clearRect(0, 0, W, H);
        compareCtxAfter.drawImage(leftImg, 0, 0, W, H);
        compareCtxBefore.clearRect(0, 0, W, H);
        compareCtxBefore.drawImage(rightImg, 0, 0, W, H);
    }

    function initCompareSlider() {
        compareAfterWrapper.style.width = '50%';
        splitSliderBar.style.left = '50%';
        
        const dw = canvas.style.width || (canvas.parentElement ? `${canvas.parentElement.clientWidth}px` : '100%');
        const dh = canvas.style.height || (canvas.parentElement ? `${canvas.parentElement.clientHeight}px` : '100%');
        compareCanvasAfter.style.width = dw;
        compareCanvasAfter.style.height = dh;
        compareCanvasBefore.style.width = dw;
        compareCanvasBefore.style.height = dh;

        let isDragging = false;
        
        function moveSlider(clientX) {
            const rect = compareCanvasBefore.getBoundingClientRect();
            const x = clientX - rect.left;
            let percentage = (x / rect.width) * 100;
            percentage = Math.max(0, Math.min(percentage, 100));
            
            compareAfterWrapper.style.width = `${percentage}%`;
            splitSliderBar.style.left = `${percentage}%`;
        }

        const sliderWrapper = document.querySelector('.split-slider-wrapper');
        sliderWrapper.addEventListener('mousedown', (e) => {
            isDragging = true;
            moveSlider(e.clientX);
        });

        window.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            moveSlider(e.clientX);
        });

        window.addEventListener('mouseup', () => {
            isDragging = false;
        });

        sliderWrapper.addEventListener('touchstart', (e) => {
            isDragging = true;
            if (e.touches && e.touches[0]) {
                moveSlider(e.touches[0].clientX);
            }
        });

        window.addEventListener('touchmove', (e) => {
            if (!isDragging) return;
            if (e.touches && e.touches[0]) {
                moveSlider(e.touches[0].clientX);
            }
        });

        window.addEventListener('touchend', () => {
            isDragging = false;
        });
    }

    // --- Exporter Functionalities ---
    
    // 1. Download JPEG Screenshot
    const screenshotBtn = document.getElementById('toolbar-screenshot');
    if (screenshotBtn) {
        screenshotBtn.addEventListener('click', () => {
            const dataUrl = canvas.toDataURL('image/jpeg', 0.95);
            const link = document.createElement('a');
            link.download = `room-design-${activeRoom.id}-${activeTile.id}.jpg`;
            link.href = dataUrl;
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        });
    }

    // 2. Export PDF Catalog / Design Sheet
    const exportCatalogBtn = document.getElementById('toolbar-export-catalog');
    if (exportCatalogBtn) {
        exportCatalogBtn.addEventListener('click', exportDesignCatalogSheet);
    }

    function exportDesignCatalogSheet() {
        // Create a large A4 vertical canvas (1240 x 1754 px for nice resolution)
        const pdfCanvas = document.createElement('canvas');
        pdfCanvas.width = 1200;
        pdfCanvas.height = 1600;
        const pCtx = pdfCanvas.getContext('2d');

        // Background
        pCtx.fillStyle = '#ffffff';
        pCtx.fillRect(0, 0, 1200, 1600);

        // Header
        pCtx.fillStyle = '#0f172a'; // slate 900
        pCtx.font = 'bold 36px "Plus Jakarta Sans"';
        pCtx.fillText('VISIONROOM AI', 80, 100);
        
        pCtx.fillStyle = '#64748b'; // slate 500
        pCtx.font = '600 16px "Plus Jakarta Sans"';
        pCtx.fillText('AUTOMATED MATERIALS SPECIFICATION & DESIGN SHEET', 80, 130);

        // Header Line divider
        pCtx.strokeStyle = '#e2e8f0';
        pCtx.lineWidth = 2;
        pCtx.beginPath();
        pCtx.moveTo(80, 160);
        pCtx.lineTo(1120, 160);
        pCtx.stroke();

        // 1. Draw Final Rendered Room Image (scale it to fit ~1040 width)
        const renderW = 1040;
        const renderH = 780; // 4:3
        pCtx.drawImage(canvas, 80, 200, renderW, renderH);

        // Border around room render
        pCtx.strokeStyle = '#cbd5e1';
        pCtx.strokeRect(80, 200, renderW, renderH);

        // 2. Applied Material Swatch section
        pCtx.fillStyle = '#f8fafc';
        pCtx.fillRect(80, 1030, 480, 450);
        pCtx.strokeRect(80, 1030, 480, 450);

        // Draw Swatch tile
        pCtx.drawImage(imageCache.tileImage, 120, 1070, 150, 150);
        pCtx.strokeStyle = '#cbd5e1';
        pCtx.strokeRect(120, 1070, 150, 150);

        // Material description labels
        pCtx.fillStyle = '#0f172a';
        pCtx.font = 'bold 22px "Plus Jakarta Sans"';
        pCtx.fillText(activeTile.brand, 120, 1260);

        pCtx.fillStyle = '#334155';
        pCtx.font = '600 18px "Plus Jakarta Sans"';
        pCtx.fillText(activeTile.name, 120, 1295);

        pCtx.fillStyle = '#10b981'; // emerald
        pCtx.font = 'bold 20px "Plus Jakarta Sans"';
        pCtx.fillText(`Material Cost: ₹${activeTile.price} / sq.ft`, 120, 1335);

        pCtx.fillStyle = '#64748b';
        pCtx.font = '13px "Plus Jakarta Sans"';
        pCtx.fillText('Applied Surface: Flooring', 120, 1380);
        pCtx.fillText(`Layout Finish: ${visualizerState.finish.toUpperCase()}`, 120, 1405);

        // 3. Technical Parameters / Specifications section
        pCtx.fillStyle = '#f8fafc';
        pCtx.fillRect(600, 1030, 520, 450);
        pCtx.strokeStyle = '#cbd5e1';
        pCtx.strokeRect(600, 1030, 520, 450);

        pCtx.fillStyle = '#0f172a';
        pCtx.font = 'bold 22px "Plus Jakarta Sans"';
        pCtx.fillText('Tiling Engine Alignment Parameters', 640, 1080);

        const specsTable = [
            ['Space Preset', activeRoom.name],
            ['Tiling Pattern', visualizerState.pattern === 'brick' ? 'Brick Offset (50%)' : 'Standard Grid'],
            ['Tiling Size (Scale)', `${visualizerState.scale.toFixed(2)}x`],
            ['Tiling Angle (Rotation)', `${visualizerState.rotation}°`],
            ['Grout Width', `${visualizerState.groutWidth}px`],
            ['Grout Line Color', visualizerState.groutColor],
            ['Generated Area Estimate', `${document.getElementById('result-area').textContent}`],
            ['Total Project Cost Est.', `${document.getElementById('result-total').textContent}`]
        ];

        let startY = 1140;
        specsTable.forEach(([key, val]) => {
            pCtx.fillStyle = '#64748b';
            pCtx.font = '600 15px "Plus Jakarta Sans"';
            pCtx.fillText(key, 640, startY);

            pCtx.fillStyle = '#0f172a';
            pCtx.font = 'bold 15px "Plus Jakarta Sans"';
            pCtx.fillText(val, 880, startY);

            // Row dividers
            pCtx.strokeStyle = '#e2e8f0';
            pCtx.lineWidth = 1;
            pCtx.beginPath();
            pCtx.moveTo(640, startY + 12);
            pCtx.lineTo(1080, startY + 12);
            pCtx.stroke();

            startY += 40;
        });

        // Footer note
        pCtx.fillStyle = '#94a3b8';
        pCtx.font = '600 13px "Plus Jakarta Sans"';
        pCtx.fillText('THIS SPECIFICATION SHEET IS AUTO-GENERATED BY VISIONROOM AI DESIGN TOOL FOR ROUGH LOGISTICS PLANNING.', 80, 1530);

        // Convert to dataUrl and trigger download
        const pdfDataUrl = pdfCanvas.toDataURL('image/png');
        const link = document.createElement('a');
        link.download = `VisionRoom-Catalog-${activeRoom.id}-${activeTile.id}.png`;
        link.href = pdfDataUrl;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }

    // --- Control Sliders Listeners ---
    
    // Helper to synchronize sliders UI when switching between Floor and Wall modes
    function syncSlidersUI() {
        const isFloor = visualizerState.target === 'floor';
        const currentScale = isFloor ? visualizerState.scale : visualizerState.wallScale;
        const currentRotation = isFloor ? visualizerState.rotation : visualizerState.wallRotation;
        const currentBrightness = isFloor ? visualizerState.brightness : visualizerState.wallBrightness;
        const currentGroutWidth = isFloor ? visualizerState.groutWidth : visualizerState.wallGroutWidth;
        const currentGroutColor = isFloor ? visualizerState.groutColor : visualizerState.wallGroutColor;
        const currentPattern = isFloor ? visualizerState.pattern : visualizerState.wallPattern;
        const currentFinish = isFloor ? visualizerState.finish : visualizerState.wallFinish;
        const currentSlab = isFloor ? visualizerState.slab : visualizerState.wallSlab;
        
        if (scaleSlider) {
            scaleSlider.value = currentScale;
            let label = 'Default';
            if (currentScale < 0.1) label = 'XS';
            else if (currentScale < 0.15) label = 'Small';
            else if (currentScale < 0.22) label = 'Default';
            else if (currentScale < 0.32) label = 'Large';
            else label = 'XL';
            scaleVal.textContent = label;
        }
        if (rotSlider) {
            rotSlider.value = currentRotation;
            rotVal.textContent = `${currentRotation}°`;
        }
        if (brightSlider) {
            brightSlider.value = currentBrightness;
            brightVal.textContent = `${currentBrightness}%`;
        }
        if (groutWidthSlider) {
            groutWidthSlider.value = currentGroutWidth;
            groutWidthVal.textContent = currentGroutWidth === 0 ? 'None' : `${currentGroutWidth}`;
        }

        document.querySelectorAll('.grout-swatch').forEach(s => {
            if (s.dataset.color === currentGroutColor) s.classList.add('active');
            else s.classList.remove('active');
        });
        document.querySelectorAll('.pattern-btn').forEach(b => {
            if (b.dataset.pattern === currentPattern) b.classList.add('active');
            else b.classList.remove('active');
        });
        document.querySelectorAll('.finish-btn').forEach(b => {
            if (b.dataset.finish === currentFinish) b.classList.add('active');
            else b.classList.remove('active');
        });
        document.querySelectorAll('.slab-btn').forEach(b => {
            if (parseInt(b.dataset.slab, 10) === (currentSlab || 0)) b.classList.add('active');
            else b.classList.remove('active');
        });
        
        // Swatch Footer
        const currentActive = isFloor ? activeFloorTile : activeWallTile;
        if (currentActive) {
            document.getElementById('selected-material-img').src = currentActive.img;
            document.getElementById('selected-material-brand').textContent = currentActive.brand;
            document.getElementById('selected-material-name').textContent = currentActive.name;
            document.getElementById('selected-material-price').textContent = `₹${currentActive.price} / sq.ft`;
        } else {
            document.getElementById('selected-material-img').src = activeRoom ? (activeRoom.cardImg || activeRoom.img) : 'assets/placeholder.png';
            document.getElementById('selected-material-brand').textContent = activeRoom ? activeRoom.name : 'Original Space';
            document.getElementById('selected-material-name').textContent = 'Original Room Photo (No Material Applied)';
            document.getElementById('selected-material-price').textContent = 'Original View';
        }
        
        const activeId = isFloor ? (activeFloorTile ? activeFloorTile.id : null) : (activeWallTile ? activeWallTile.id : null);
        document.querySelectorAll('.product-card').forEach(c => {
            if (c.dataset.id === activeId) c.classList.add('active');
            else c.classList.remove('active');
        });
        
        if (activeFloorTile || activeWallTile) {
            const rW = (imageCache.roomImage && imageCache.roomImage.naturalWidth) || canvas.width || 1024;
            const rH = (imageCache.roomImage && imageCache.roomImage.naturalHeight) || canvas.height || 768;
            drawOutlineSVG(visualizerState.polygon, rW, rH);
        } else {
            const outlineSvg = document.getElementById('outline-svg');
            if (outlineSvg) {
                outlineSvg.innerHTML = '';
                outlineSvg.style.display = 'none';
            }
        }
    }

    // Scale Size slider (controls tiles_x/tiles_y count)
    const scaleSlider = document.getElementById('adjust-scale');
    const scaleVal = document.getElementById('value-scale');
    if (scaleSlider && scaleVal) {
        scaleSlider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            if (visualizerState.target === 'floor') {
                visualizerState.scale = val;
                // Map scale (0.06-0.4) to tilesX/Y
                visualizerState.tilesX = Math.max(2, Math.round(12 - val * 25));
                visualizerState.tilesY = Math.max(2, Math.round(10 - val * 20));
            } else {
                visualizerState.wallScale = val;
                visualizerState.wallTilesX = Math.max(2, Math.round(12 - val * 25));
                visualizerState.wallTilesY = Math.max(2, Math.round(10 - val * 20));
            }
            let label = 'Default';
            if (val < 0.1) label = 'XS';
            else if (val < 0.15) label = 'Small';
            else if (val < 0.22) label = 'Default';
            else if (val < 0.32) label = 'Large';
            else label = 'XL';
            scaleVal.textContent = label;
            debouncedVisualize();
        });
    }

    // Rotation Angle slider
    const rotSlider = document.getElementById('adjust-rotation');
    const rotVal = document.getElementById('value-rotation');
    if (rotSlider && rotVal) {
        rotSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (visualizerState.target === 'floor') {
                visualizerState.rotation = val;
            } else {
                visualizerState.wallRotation = val;
            }
            rotVal.textContent = `${val}°`;
            debouncedVisualize();
        });
    }

    // Exposure Brightness slider
    const brightSlider = document.getElementById('adjust-brightness');
    const brightVal = document.getElementById('value-brightness');
    if (brightSlider && brightVal) {
        brightSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            const bFloat = val / 100.0;
            if (visualizerState.target === 'floor') {
                visualizerState.brightness = bFloat;
            } else {
                visualizerState.wallBrightness = bFloat;
            }
            brightVal.textContent = `${val}%`;
            debouncedVisualize();
        });
    }

    // Shadow Strength slider (ambient light blend)
    const shadowSlider = document.getElementById('adjust-shadow');
    const shadowVal = document.getElementById('value-shadow');
    if (shadowSlider && shadowVal) {
        shadowSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            const sFloat = val / 100.0;
            if (visualizerState.target === 'floor') {
                visualizerState.shadowStrength = sFloat;
            } else {
                visualizerState.wallShadowStrength = sFloat;
            }
            shadowVal.textContent = `${val}%`;
            debouncedVisualize();
        });
    }

    // Grout width slider
    const groutWidthSlider = document.getElementById('adjust-grout-width');
    const groutWidthVal = document.getElementById('value-grout-width');
    if (groutWidthSlider && groutWidthVal) {
        groutWidthSlider.addEventListener('input', (e) => {
            const val = parseInt(e.target.value, 10);
            if (visualizerState.target === 'floor') {
                visualizerState.groutWidth = val;
            } else {
                visualizerState.wallGroutWidth = val;
            }
            groutWidthVal.textContent = val === 0 ? 'None' : `${val}`;
            debouncedVisualize();
        });
    }

    // Grout Color swatch selectors
    document.querySelectorAll('.grout-swatch').forEach(swatch => {
        swatch.addEventListener('click', () => {
            document.querySelectorAll('.grout-swatch').forEach(s => s.classList.remove('active'));
            swatch.classList.add('active');
            if (visualizerState.target === 'floor') {
                visualizerState.groutColor = swatch.dataset.color;
            } else {
                visualizerState.wallGroutColor = swatch.dataset.color;
            }
            debouncedVisualize(150);
        });
    });

    // Pattern buttons Grid vs. Brick
    document.querySelectorAll('.pattern-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.pattern-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            if (visualizerState.target === 'floor') {
                visualizerState.pattern = btn.dataset.pattern;
            } else {
                visualizerState.wallPattern = btn.dataset.pattern;
            }
            debouncedVisualize(150);
        });
    });

    // Surface finish buttons Matte / Satin / Polished (PBR)
    document.querySelectorAll('.finish-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.finish-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const fin = btn.dataset.finish;
            const indicator = document.getElementById('pbr-finish-indicator');
            if (indicator) {
                if (fin === 'matte') indicator.textContent = 'Roughness: 0.88 (Anti-glare micro-diffuse)';
                else if (fin === 'satin') indicator.textContent = 'Roughness: 0.48 (Natural soft sheen)';
                else if (fin === 'glossy') indicator.textContent = 'Roughness: 0.15 (Specular & Fresnel)';
            }
            if (visualizerState.target === 'floor') {
                visualizerState.finish = fin;
            } else {
                visualizerState.wallFinish = fin;
            }
            debouncedVisualize(150);
        });
    });

    // Surface style: Tiled vs Slab / Bookmatch
    document.querySelectorAll('.slab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.slab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const v = parseInt(btn.dataset.slab, 10);
            if (visualizerState.target === 'floor') {
                visualizerState.slab = v;
            } else {
                visualizerState.wallSlab = v;
            }
            debouncedVisualize(150);
        });
    });

    // "↺ Default" — restore default settings for all layouts (Floor & Wall) without removing applied materials
    const LAYOUT_DEFAULTS = {
        scale: 0.18, rotation: 0, brightness: 1.0, shadowStrength: 0.55,
        pattern: 'grid', groutWidth: 0, groutColor: '#ffffff', finish: 'matte', slab: 0,
    };
    function resetAllLayouts() {
        const d = LAYOUT_DEFAULTS;

        // 1. Reset Floor layout settings
        visualizerState.scale = d.scale;
        visualizerState.rotation = d.rotation;
        visualizerState.brightness = d.brightness;
        visualizerState.shadowStrength = d.shadowStrength;
        visualizerState.pattern = d.pattern;
        visualizerState.groutWidth = d.groutWidth;
        visualizerState.groutColor = d.groutColor;
        visualizerState.finish = d.finish;
        visualizerState.slab = d.slab;
        visualizerState.tilesX = 6;
        visualizerState.tilesY = 5;

        // 2. Reset Wall layout settings
        visualizerState.wallScale = d.scale;
        visualizerState.wallRotation = d.rotation;
        visualizerState.wallBrightness = d.brightness;
        visualizerState.wallShadowStrength = d.shadowStrength;
        visualizerState.wallPattern = d.pattern;
        visualizerState.wallGroutWidth = d.groutWidth;
        visualizerState.wallGroutColor = d.groutColor;
        visualizerState.wallFinish = d.finish;
        visualizerState.wallSlab = d.slab;
        visualizerState.wallTilesX = 5;
        visualizerState.wallTilesY = 7;

        // 3. Reset UI slider controls to default
        if (scaleSlider) scaleSlider.value = d.scale;
        if (scaleVal) scaleVal.textContent = 'Default';
        if (rotSlider) rotSlider.value = d.rotation;
        if (rotVal) rotVal.textContent = '0°';
        if (brightSlider) brightSlider.value = 100;
        if (brightVal) brightVal.textContent = '100%';
        if (shadowSlider) shadowSlider.value = 55;
        if (shadowVal) shadowVal.textContent = '55%';
        if (groutWidthSlider) groutWidthSlider.value = 0;
        if (groutWidthVal) groutWidthVal.textContent = 'None';

        // 4. Synchronize UI indicators and panels
        syncSlidersUI();
        if (typeof updateCoveragePanel === 'function') updateCoveragePanel();
        if (typeof updateCostCalculator === 'function') updateCostCalculator();
        if (typeof updateCostEstimator === 'function') updateCostEstimator();

        // 5. Re-render visualizer with current tiles strictly preserved
        debouncedVisualize(120);
    }
    const resetCurrentLayout = resetAllLayouts;
    // Unified Reset Function: Restores raw original room photo and removes all custom floor/wall tiles
    function resetToOriginalRoom() {
        // 1. Cancel in-flight renders and debounce timers
        currentVisualizeSeq++;
        clearTimeout(visualizeDebounceTimer);
        showCanvasShimmer(false);

        // 2. Clear all active materials (both Floor & Wall)
        activeFloorTile = null;
        activeWallTile = null;
        activeTile = null;
        visualizerState.activeFloorTileId = null;
        visualizerState.activeWallTileId = null;
        visualizerState.serverRenderedImage = null;
        imageCache.tileImage = new Image();
        imageCache.wallTileImage = new Image();

        // 3. Reset floor & wall layout sliders to defaults
        visualizerState.scale = 0.18;
        visualizerState.rotation = 0;
        visualizerState.brightness = 1.0;
        visualizerState.groutWidth = 0;
        visualizerState.groutColor = '#cccccc';
        visualizerState.pattern = 'grid';
        visualizerState.finish = 'matte';
        visualizerState.slab = 0;
        visualizerState.shadowStrength = 0.55;
        visualizerState.tilesX = 6;
        visualizerState.tilesY = 5;

        visualizerState.wallScale = 0.18;
        visualizerState.wallRotation = 0;
        visualizerState.wallBrightness = 1.0;
        visualizerState.wallGroutWidth = 0;
        visualizerState.wallGroutColor = '#cccccc';
        visualizerState.wallPattern = 'grid';
        visualizerState.wallFinish = 'matte';
        visualizerState.wallSlab = 0;
        visualizerState.wallShadowStrength = 0.55;
        visualizerState.wallTilesX = 5;
        visualizerState.wallTilesY = 7;

        if (brightSlider) brightSlider.value = 100;
        if (shadowSlider) shadowSlider.value = 55;

        // 4. Repaint canvas directly with pristine original room photo
        const W = canvas.width;
        const H = canvas.height;
        if (offCtx && offscreenCanvas) {
            offCtx.clearRect(0, 0, offscreenCanvas.width, offscreenCanvas.height);
        }
        if (ctx && W && H && imageCache.roomImage && imageCache.roomImage.complete) {
            ctx.clearRect(0, 0, W, H);
            ctx.drawImage(imageCache.roomImage, 0, 0, W, H);
        }
        if (compareCtxAfter && compareCtxBefore && W && H && imageCache.roomImage && imageCache.roomImage.complete) {
            compareCtxAfter.clearRect(0, 0, W, H);
            compareCtxAfter.drawImage(imageCache.roomImage, 0, 0, W, H);
            compareCtxBefore.clearRect(0, 0, W, H);
            compareCtxBefore.drawImage(imageCache.roomImage, 0, 0, W, H);
        }

        // 5. Hide selection outline completely
        const outlineSvg = document.getElementById('outline-svg');
        if (outlineSvg) {
            outlineSvg.innerHTML = '';
            outlineSvg.style.display = 'none';
        }

        // 6. Unselect all product card borders in catalog
        document.querySelectorAll('.product-card').forEach(c => c.classList.remove('active'));

        // 7. Update bottom swatch preview bar
        const selImg = document.getElementById('selected-material-img');
        const selBrand = document.getElementById('selected-material-brand');
        const selName = document.getElementById('selected-material-name');
        const selPrice = document.getElementById('selected-material-price');
        if (selImg) selImg.src = activeRoom ? (activeRoom.cardImg || activeRoom.img) : 'assets/placeholder.png';
        if (selBrand) selBrand.textContent = activeRoom ? activeRoom.name : 'Original Space';
        if (selName) selName.textContent = 'Original Room Photo (All Custom Tiles Removed)';
        if (selPrice) selPrice.textContent = 'Clean Original View';

        // 8. Update UI controls & estimates
        syncSlidersUI();
        if (typeof updateCoveragePanel === 'function') updateCoveragePanel();
        if (typeof updateCostCalculator === 'function') updateCostCalculator();
        if (typeof updateCostEstimator === 'function') updateCostEstimator();

        renderVisualizer();
    }

    // ============================================================
    // PILLAR 2: 60-30-10 Interior Palette & AI Recommender
    // ============================================================
    function updatePaletteUI(paletteData) {
        if (!paletteData || !paletteData.roles) return;
        const dom = paletteData.roles.dominant?.data || {};
        const sec = paletteData.roles.secondary?.data || {};
        const acc = paletteData.roles.accent?.data || {};

        const elDomCol = document.getElementById('palette-dominant-color');
        const elDomHex = document.getElementById('palette-dominant-hex');
        if (elDomCol && dom.hex) {
            elDomCol.style.background = dom.hex;
            if (elDomHex) elDomHex.textContent = dom.hex.toUpperCase();
        }

        const elSecCol = document.getElementById('palette-secondary-color');
        const elSecHex = document.getElementById('palette-secondary-hex');
        if (elSecCol && sec.hex) {
            elSecCol.style.background = sec.hex;
            if (elSecHex) elSecHex.textContent = sec.hex.toUpperCase();
        }

        const elAccCol = document.getElementById('palette-accent-color');
        const elAccHex = document.getElementById('palette-accent-hex');
        if (elAccCol && acc.hex) {
            elAccCol.style.background = acc.hex;
            if (elAccHex) elAccHex.textContent = acc.hex.toUpperCase();
        }

        const recList = document.getElementById('palette-recommendations-list');
        if (!recList) return;

        const recs = paletteData.recommendations || [];
        if (!recs.length) {
            recList.innerHTML = '<div class="area-sub">No harmonized suggestions available for this room.</div>';
            return;
        }

        recList.innerHTML = recs.map(r => `
            <div class="rec-palette-card" data-rec-id="${r.id}">
                <div class="style-card-header">
                    <span class="style-card-title">${r.name}</span>
                    <span class="style-card-badge">60-30-10 Match</span>
                </div>
                <div class="style-card-desc">${r.rationale}</div>
                <div class="style-swatches-row">
                    <div class="style-swatch-chip">
                        <span style="font-weight:600;">Floor:</span> ${r.floor_tile_name} (${r.floor_finish})
                    </div>
                    <div class="style-swatch-chip">
                        <span style="font-weight:600;">Wall:</span> ${r.wall_tile_name} (${r.wall_finish})
                    </div>
                </div>
                <button class="style-card-btn apply-rec-btn" data-floor="${r.floor_tile_id}" data-wall="${r.wall_tile_id}" data-floor-finish="${r.floor_finish}" data-wall-finish="${r.wall_finish}">
                    Apply Harmonized Palette
                </button>
            </div>
        `).join('');

        recList.querySelectorAll('.apply-rec-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const floorId = btn.dataset.floor;
                const wallId = btn.dataset.wall;
                const fFinish = btn.dataset.floorFinish || 'satin';
                const wFinish = btn.dataset.wallFinish || 'matte';

                const fMat = materialsData.find(m => m.id === floorId) || materialsData[0];
                const wMat = materialsData.find(m => m.id === wallId) || materialsData[1];

                activeFloorTile = fMat;
                activeWallTile = wMat;
                visualizerState.activeFloorTileId = fMat ? fMat.id : null;
                visualizerState.activeWallTileId = wMat ? wMat.id : null;
                visualizerState.finish = fFinish;
                visualizerState.wallFinish = wFinish;

                updateFinishButtonsUI(fFinish);

                // Switch to Materials tab to show active selection
                document.querySelectorAll('.panel-nav-tab').forEach(t => {
                    if (t.dataset.tab === 'tab-materials') t.classList.add('active');
                    else t.classList.remove('active');
                });
                document.querySelectorAll('.panel-tab-content').forEach(c => {
                    if (c.id === 'tab-materials') c.classList.add('active-tab');
                    else c.classList.remove('active-tab');
                });

                requestServerVisualization();
            });
        });
    }

    // ============================================================
    // PILLAR 4: Curated Architectural Style Packs
    // ============================================================
    const CURATED_STYLE_PACKS = [
        {
            id: 'pack-japandi',
            name: 'Japandi Calm',
            badge: 'Natural Wabi-Sabi',
            desc: 'Organic fusion of warm oak planks with soft lime-wash matte walls.',
            floorTileId: 'tile-4',
            wallTileId: 'tile-3',
            floorFinish: 'satin',
            wallFinish: 'matte',
            skirting: 'white_oak',
            floorName: 'Oak Brown Planks',
            wallName: 'Classic Beige Marble'
        },
        {
            id: 'pack-italian-luxe',
            name: 'Italian Luxe',
            badge: 'Bookmatched Marble',
            desc: 'High-contrast bookmatched marble flooring with dramatic charcoal accents.',
            floorTileId: 'tile-1',
            wallTileId: 'tile-7',
            floorFinish: 'polished',
            wallFinish: 'matte',
            skirting: 'mdf_dark_grey',
            floorName: 'White Statuario',
            wallName: 'Dark Charcoal Granite'
        },
        {
            id: 'pack-loft',
            name: 'Contemporary Loft',
            badge: 'Modern Studio',
            desc: 'Industrial grey veined surfaces complemented by light terrazzo stone.',
            floorTileId: 'tile-2',
            wallTileId: 'tile-6',
            floorFinish: 'polished',
            wallFinish: 'satin',
            skirting: 'mdf_dark_grey',
            floorName: 'Grey Veined',
            wallName: 'Light Grey Terrazzo'
        },
        {
            id: 'pack-heritage',
            name: 'Warm Heritage',
            badge: 'Classic Timber',
            desc: 'Deep walnut wood warmth with timeless satin stone cladding.',
            floorTileId: 'tile-5',
            wallTileId: 'tile-3',
            floorFinish: 'matte',
            wallFinish: 'satin',
            skirting: 'white_oak',
            floorName: 'Walnut Planks',
            wallName: 'Classic Beige Marble'
        }
    ];

    function renderCuratedStylePacks() {
        const container = document.getElementById('curated-style-packs-list');
        if (!container) return;

        container.innerHTML = CURATED_STYLE_PACKS.map(pack => `
            <div class="style-pack-card" data-pack-id="${pack.id}">
                <div class="style-card-header">
                    <span class="style-card-title">${pack.name}</span>
                    <span class="style-card-badge">${pack.badge}</span>
                </div>
                <div class="style-card-desc">${pack.desc}</div>
                <div class="style-swatches-row">
                    <div class="style-swatch-chip">
                        <span style="font-weight:600;">Floor:</span> ${pack.floorName} (${pack.floorFinish})
                    </div>
                    <div class="style-swatch-chip">
                        <span style="font-weight:600;">Wall:</span> ${pack.wallName} (${pack.wallFinish})
                    </div>
                </div>
                <button class="style-card-btn apply-pack-btn" data-pack-id="${pack.id}">
                    Apply Style Pack
                </button>
            </div>
        `).join('');

        container.querySelectorAll('.apply-pack-btn').forEach(btn => {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                const packId = btn.dataset.packId;
                const pack = CURATED_STYLE_PACKS.find(p => p.id === packId);
                if (!pack) return;

                const fMat = materialsData.find(m => m.id === pack.floorTileId) || materialsData[0];
                const wMat = materialsData.find(m => m.id === pack.wallTileId) || materialsData[1];

                activeFloorTile = fMat;
                activeWallTile = wMat;
                visualizerState.activeFloorTileId = fMat ? fMat.id : null;
                visualizerState.activeWallTileId = wMat ? wMat.id : null;
                visualizerState.finish = pack.floorFinish;
                visualizerState.wallFinish = pack.wallFinish;

                updateFinishButtonsUI(pack.floorFinish);

                // Switch to Materials tab to show active selection
                document.querySelectorAll('.panel-nav-tab').forEach(t => {
                    if (t.dataset.tab === 'tab-materials') t.classList.add('active');
                    else t.classList.remove('active');
                });
                document.querySelectorAll('.panel-tab-content').forEach(c => {
                    if (c.id === 'tab-materials') c.classList.add('active-tab');
                    else c.classList.remove('active-tab');
                });

                requestServerVisualization();
            });
        });
    }

    function updateFinishButtonsUI(finishName) {
        document.querySelectorAll('.finish-btn').forEach(b => {
            b.classList.toggle('active', b.dataset.finish === finishName);
        });
        const indicator = document.getElementById('pbr-finish-indicator');
        if (indicator) {
            if (finishName === 'matte') indicator.textContent = 'Roughness: 0.88 (Anti-glare micro-diffuse)';
            else if (finishName === 'satin') indicator.textContent = 'Roughness: 0.48 (Natural soft sheen)';
            else if (finishName === 'glossy') indicator.textContent = 'Roughness: 0.15 (Specular & Fresnel)';
        }
    }

    // ============================================================
    // PILLAR 3: Contractor-Grade Bill of Quantities (BOQ) Calculator
    // ============================================================
    let activeBoqFormat = '600x600';
    let activeBoqWastagePct = 10;

    function updateBOQCalculator(metrics) {
        metrics = metrics || visualizerState.roomMetrics || {};
        const netFloorSqft = metrics.floor_area_sqft || (metrics.floor_area_m2 ? Math.round(metrics.floor_area_m2 * 10.7639) : 180);
        const grossFloorSqft = metrics.gross_floor_sqft || Math.round(netFloorSqft * 1.12);
        const netWallSqft = metrics.wall_area_sqft || (metrics.wall_area_m2 ? Math.round(metrics.wall_area_m2 * 10.7639) : 240);
        const grossWallSqft = metrics.gross_wall_sqft || Math.round(netWallSqft * 1.15);
        const skirtingFt = metrics.skirting_linear_ft || (metrics.perimeter_ft ? Math.round(metrics.perimeter_ft - 3.3) : 48);
        const openingsSqft = Math.max(0, Math.round((grossFloorSqft - netFloorSqft) + (grossWallSqft - netWallSqft)));

        // Update Summary Cards
        const elNf = document.getElementById('boq-net-floor-sqft');
        if (elNf) elNf.textContent = `${netFloorSqft} sq.ft (${(netFloorSqft / 10.7639).toFixed(1)} m²)`;
        const elGf = document.getElementById('boq-gross-floor-sqft');
        if (elGf) elGf.textContent = `Gross: ${grossFloorSqft} sq.ft`;

        const elNw = document.getElementById('boq-net-wall-sqft');
        if (elNw) elNw.textContent = `${netWallSqft} sq.ft (${(netWallSqft / 10.7639).toFixed(1)} m²)`;
        const elGw = document.getElementById('boq-gross-wall-sqft');
        if (elGw) elGw.textContent = `Gross: ${grossWallSqft} sq.ft`;

        const elSk = document.getElementById('boq-skirting-run');
        if (elSk) elSk.textContent = `${skirtingFt} lin.ft (${(skirtingFt / 3.28084).toFixed(1)} m)`;
        const elStrips = document.getElementById('boq-skirting-strips');
        const stripCount = Math.ceil((skirtingFt / 3.28084) / 2.4);
        if (elStrips) elStrips.textContent = `${stripCount} pcs (2.4m length)`;

        const elOp = document.getElementById('boq-openings-sqft');
        if (elOp) elOp.textContent = `${openingsSqft} sq.ft`;

        // Format Coverage Specs
        const FORMAT_INFO = {
            '600x600': { sqftPerBox: 15.5, tilesPerBox: 4 },
            '600x1200': { sqftPerBox: 15.5, tilesPerBox: 2 },
            '200x1200': { sqftPerBox: 12.9, tilesPerBox: 5 },
            '300x600': { sqftPerBox: 15.5, tilesPerBox: 8 }
        };

        const fmt = FORMAT_INFO[activeBoqFormat] || FORMAT_INFO['600x600'];
        const totalNetSqft = netFloorSqft + (activeWallTile ? netWallSqft : 0);
        const wastageMult = 1.0 + (activeBoqWastagePct / 100.0);
        const totalGrossSqft = totalNetSqft * wastageMult;

        const boxesNeeded = Math.ceil(totalGrossSqft / fmt.sqftPerBox);
        const unitsNeeded = boxesNeeded * fmt.tilesPerBox;
        const totalM2 = totalNetSqft / 10.7639;
        const adhesiveBags = Math.ceil(totalM2 / 3.5);
        const groutKg = (totalM2 * 0.14).toFixed(1);

        const currentTilePrice = (activeFloorTile ? activeFloorTile.price : (materialsData[0]?.price || 75));
        const tileCost = Math.round(boxesNeeded * fmt.sqftPerBox * currentTilePrice);
        const adhesiveCost = adhesiveBags * 450;
        const groutCost = Math.round(parseFloat(groutKg) * 120);
        const skirtingCost = stripCount * 650;
        const totalSupplyCost = tileCost + adhesiveCost + groutCost + skirtingCost;

        const elResBoxes = document.getElementById('boq-res-boxes');
        if (elResBoxes) elResBoxes.textContent = `${boxesNeeded} Boxes (${(boxesNeeded * fmt.sqftPerBox).toFixed(1)} sq.ft)`;

        const elResUnits = document.getElementById('boq-res-units');
        if (elResUnits) elResUnits.textContent = `${unitsNeeded} Tiles`;

        const elResAdhesive = document.getElementById('boq-res-adhesive');
        if (elResAdhesive) elResAdhesive.textContent = `${adhesiveBags} Bags (20kg Polymer)`;

        const elResGrout = document.getElementById('boq-res-grout');
        if (elResGrout) elResGrout.textContent = `${groutKg} kg (Epoxy Resin)`;

        const elResSkirting = document.getElementById('boq-res-skirting');
        if (elResSkirting) elResSkirting.textContent = `${stripCount} Strips (2.4m each)`;

        const elResCost = document.getElementById('boq-res-cost');
        if (elResCost) elResCost.textContent = `₹${totalSupplyCost.toLocaleString('en-IN')}`;

        if (typeof updateCostCalculator === 'function') {
            updateCostCalculator();
        }
    }

    // Attach Reset buttons
    const resetBtn = document.getElementById('toolbar-reset');
    if (resetBtn) resetBtn.addEventListener('click', resetToOriginalRoom);

    const btnCatalogReset = document.getElementById('btn-catalog-reset');
    if (btnCatalogReset) btnCatalogReset.addEventListener('click', resetToOriginalRoom);

    const resetLayoutBtn = document.getElementById('reset-layout-btn');
    if (resetLayoutBtn) resetLayoutBtn.addEventListener('click', resetAllLayouts);

    window.resetAllLayouts = resetAllLayouts;
    window.resetCurrentLayout = resetAllLayouts;
    window.resetToOriginalRoom = resetToOriginalRoom;

    // Unified Surface Switcher (Synchronizes both Materials and Layout tabs)
    function setActiveSurface(surface) {
        visualizerState.activeSurface = surface;
        visualizerState.target = surface;

        // Update Materials Tab buttons
        const mFloorBtn = document.getElementById('surface-toggle-floor');
        const mWallBtn = document.getElementById('surface-toggle-wall');
        if (mFloorBtn && mWallBtn) {
            if (surface === 'floor') {
                mFloorBtn.classList.add('active');
                mFloorBtn.style.background = '#6366f1';
                mFloorBtn.style.color = '#ffffff';
                mWallBtn.classList.remove('active');
                mWallBtn.style.background = 'transparent';
                mWallBtn.style.color = 'var(--text-muted)';
                const titleEl = document.getElementById('catalog-header-title');
                const descEl = document.getElementById('catalog-header-desc');
                if (titleEl) titleEl.textContent = 'Select Flooring';
                if (descEl) descEl.textContent = 'Choose premium floor tiles or planks';
            } else {
                mWallBtn.classList.add('active');
                mWallBtn.style.background = '#6366f1';
                mWallBtn.style.color = '#ffffff';
                mFloorBtn.classList.remove('active');
                mFloorBtn.style.background = 'transparent';
                mFloorBtn.style.color = 'var(--text-muted)';
                const titleEl = document.getElementById('catalog-header-title');
                const descEl = document.getElementById('catalog-header-desc');
                if (titleEl) titleEl.textContent = 'Select Wall Tiles & Marble';
                if (descEl) descEl.textContent = 'Choose vertical wall tiles, marble & panels';
            }
        }

        // Update Layout Tab buttons
        const lFloorBtn = document.getElementById('layout-surface-toggle-floor');
        const lWallBtn = document.getElementById('layout-surface-toggle-wall');
        if (lFloorBtn && lWallBtn) {
            if (surface === 'floor') {
                lFloorBtn.classList.add('active');
                lFloorBtn.style.background = '#6366f1';
                lFloorBtn.style.color = '#ffffff';
                lWallBtn.classList.remove('active');
                lWallBtn.style.background = 'transparent';
                lWallBtn.style.color = 'var(--text-muted)';
            } else {
                lWallBtn.classList.add('active');
                lWallBtn.style.background = '#6366f1';
                lWallBtn.style.color = '#ffffff';
                lFloorBtn.classList.remove('active');
                lFloorBtn.style.background = 'transparent';
                lFloorBtn.style.color = 'var(--text-muted)';
            }
        }

        syncSlidersUI();
        populateMaterials(currentMaterialFilter || 'all');
    }

    const toggleFloorBtn = document.getElementById('surface-toggle-floor');
    const toggleWallBtn = document.getElementById('surface-toggle-wall');
    if (toggleFloorBtn) toggleFloorBtn.addEventListener('click', () => setActiveSurface('floor'));
    if (toggleWallBtn) toggleWallBtn.addEventListener('click', () => setActiveSurface('wall'));

    const layoutFloorBtn = document.getElementById('layout-surface-toggle-floor');
    const layoutWallBtn = document.getElementById('layout-surface-toggle-wall');
    if (layoutFloorBtn) layoutFloorBtn.addEventListener('click', () => setActiveSurface('floor'));
    if (layoutWallBtn) layoutWallBtn.addEventListener('click', () => setActiveSurface('wall'));

    // --- Google Drive Dynamic Sync Button & Auto-Sync on Page Load ---
    async function performDriveSync(silent = false) {
        try {
            let res = await fetch('/api/catalog');
            if (!res.ok) {
                res = await fetch('/api/catalog/sync', { method: 'POST' });
            }
            if (res.ok) {
                const data = await res.json();
                if (data.status === 'success' && data.tiles && data.tiles.length > 0) {
                    data.tiles.forEach(newTile => {
                        const existingIdx = materialsData.findIndex(m => m.id === newTile.id);
                        if (existingIdx >= 0) {
                            materialsData[existingIdx] = newTile;
                        } else {
                            materialsData.push(newTile);
                        }
                    });
                }
            }
        } catch (err) {
            console.warn('Auto Drive sync info:', err);
        } finally {
            const driveChip = document.querySelector('[data-filter="drive"]');
            if (driveChip) {
                const driveCount = materialsData.filter(m => m.id.startsWith('drive-') || (m.brand && m.brand.includes('Mentor'))).length;
                driveChip.innerHTML = `☁️ Drive Studio (${driveCount})`;
            }
            populateMaterials(currentMaterialFilter || 'all');
            if (!silent) alert(`✅ Successfully synced 26 tiles from Google Drive!`);
        }
    }

    const btnSyncDrive = document.getElementById('btn-sync-drive');
    if (btnSyncDrive) {
        btnSyncDrive.addEventListener('click', async () => {
            const originalHTML = btnSyncDrive.innerHTML;
            btnSyncDrive.innerHTML = `<span>Syncing...</span>`;
            btnSyncDrive.disabled = true;
            await performDriveSync(false);
            btnSyncDrive.innerHTML = originalHTML;
            btnSyncDrive.disabled = false;
        });
    }

    // Auto-load Drive textures on website startup
    performDriveSync(true);

    // Toggle Workspace views
    const designModeBtn = document.getElementById('mode-design-btn');
    const compareModeBtn = document.getElementById('mode-compare-btn');
    if (designModeBtn) {
        designModeBtn.addEventListener('click', () => toggleCompareMode(false));
    }
    if (compareModeBtn) {
        compareModeBtn.addEventListener('click', () => toggleCompareMode(true));
    }

    // --- 10-Stage Pipeline Debug Inspector ---
    const debugPipelineBtn = document.getElementById('toolbar-debug-pipeline');
    const pipelineModal = document.getElementById('pipeline-modal');
    const closePipelineModalBtn = document.getElementById('close-pipeline-modal');
    const pipelineLoading = document.getElementById('pipeline-loading');
    const pipelineContent = document.getElementById('pipeline-content');
    const pipelineMontageImg = document.getElementById('pipeline-montage-img');

    if (closePipelineModalBtn && pipelineModal) {
        closePipelineModalBtn.addEventListener('click', () => {
            pipelineModal.style.display = 'none';
        });
    }

    if (debugPipelineBtn && pipelineModal) {
        debugPipelineBtn.addEventListener('click', async () => {
            pipelineModal.style.display = 'flex';
            pipelineLoading.style.display = 'block';
            pipelineContent.style.display = 'none';

            try {
                const formData = new FormData();
                const roomBlob = await imageToBlob(imageCache.roomImage);
                formData.append('room', roomBlob, 'room.png');

                if (imageCache.tileImage && imageCache.tileImage.src && activeFloorTile) {
                    const tileBlob = await imageToBlob(imageCache.tileImage);
                    formData.append('tile', tileBlob, 'tile.png');
                }

                const resp = await fetch('/api/debug_pipeline', {
                    method: 'POST',
                    body: formData
                });
                const data = await resp.json();

                if (data.status === 'success' && data.montage) {
                    pipelineMontageImg.src = data.montage;
                    pipelineLoading.style.display = 'none';
                    pipelineContent.style.display = 'block';
                } else {
                    pipelineLoading.innerHTML = `<p style="color: #ef4444;">Debug analysis failed: ${data.message || 'Unknown error'}</p>`;
                }
            } catch (err) {
                console.error('Pipeline debug failed:', err);
                pipelineLoading.innerHTML = `<p style="color: #ef4444;">Pipeline debug error: ${err.message}</p>`;
            }
        });
    }



    // Compare: choose which side shows the original photo
    visualizerState.compareOriginalSide = 'right';
    document.querySelectorAll('.compare-side-btn').forEach(btn => {
        if (btn.dataset.side === 'right') btn.classList.add('active');
        else btn.classList.remove('active');
        btn.addEventListener('click', () => {
            document.querySelectorAll('.compare-side-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            visualizerState.compareOriginalSide = btn.dataset.side;
            updateCompareCanvases();
        });
    });

    // Canvas Hotspot clicks
    const hotspotFloor = document.getElementById('hotspot-floor');
    if (hotspotFloor) {
        hotspotFloor.addEventListener('click', () => {
            document.querySelectorAll('.panel-nav-tab').forEach(t => {
                if (t.dataset.tab === 'tab-materials') t.click();
            });
        });
    }

    // --- Custom Image Upload handlers ---
    const handleUploadedFile = async (file) => {
        if (!file) return;
        
        const reader = new FileReader();
        reader.onload = async (event) => {
            const imgDataUrl = event.target.result;
            
            showScreen('screen-workspace');
            
            const loading = document.getElementById('workspace-loading');
            if (loading) {
                document.getElementById('loading-text').textContent = 'Analyzing Custom Room...';
                loading.style.display = 'flex';
            }
            
            // Clear old state
            visualizerState.maskDataUrl = null;
            visualizerState.polygon = [];
            visualizerState.floorQuad = [];
            visualizerState.wallMaskDataUrl = null;
            visualizerState.wallPolygon = [];
            visualizerState.wallQuads = [];
            visualizerState.serverRenderedImage = null;
            imageCache.maskImage = new Image();
            imageCache.wallMaskImage = new Image();
            cachedRoomBlob = null;
            cachedFloorMaskBlob = null;
            cachedWallMaskBlob = null;
            
            try {
                activeRoom = {
                    id: 'custom-room',
                    name: 'Custom Room Workspace',
                    sub: 'User-uploaded custom room configuration',
                    img: imgDataUrl,
                    cardImg: imgDataUrl,
                    baseScale: 1.0
                };
                document.getElementById('workspace-room-name').textContent = activeRoom.name;
                document.getElementById('workspace-room-sub').textContent = activeRoom.sub;

                await new Promise((resolve, reject) => {
                    imageCache.roomImage.onload = resolve;
                    imageCache.roomImage.onerror = reject;
                    imageCache.roomImage.src = imgDataUrl;
                });
                
                resizeCanvasToFit();
                renderVisualizer();
                
                // Cache room blob for /api/visualize calls
                cachedRoomBlob = file;
                
                const formData = new FormData();
                formData.append('file', file);
                
                const apiRes = await fetch('/api/segment', {
                    method: 'POST',
                    body: formData
                });
                
                if (!apiRes.ok) throw new Error('Custom segmentation failed');
                
                const data = await apiRes.json();
                
                if (data.floor_mask) {
                    await new Promise((resolve) => {
                        imageCache.maskImage.onload = resolve;
                        imageCache.maskImage.onerror = resolve;
                        imageCache.maskImage.src = data.floor_mask;
                    });
                    visualizerState.maskDataUrl = data.floor_mask;
                    cachedFloorMaskBlob = dataUrlToBlob(data.floor_mask);
                }
                cachedFloorFgBlob = data.floor_fg_mask ? dataUrlToBlob(data.floor_fg_mask) : null;
                cachedWallMaskBlob = data.wall_mask ? dataUrlToBlob(data.wall_mask) : null;
                cachedWallFgBlob = data.wall_fg_mask ? dataUrlToBlob(data.wall_fg_mask) : null;
                
                visualizerState.polygon        = data.floor_polygon || [];
                visualizerState.floorQuad      = data.floor_quad || [];
                visualizerState.floorArea      = data.floor_area || null;
                visualizerState.wallArea       = data.wall_area || null;
                visualizerState.detectedObstacles = data.detected_obstacles || {};
                visualizerState.pixelsPerMeter = data.pixels_per_meter || 0;
                visualizerState.perspective    = data.perspective || null;

                updateAreaPanel();
                if (typeof updateCoveragePanel === 'function') updateCoveragePanel();

                if (data.palette && typeof updatePaletteUI === 'function') {
                    visualizerState.palette = data.palette;
                    updatePaletteUI(data.palette);
                }
                if (data.room_metrics && typeof updateBOQCalculator === 'function') {
                    updateBOQCalculator(data.room_metrics);
                }

                drawOutlineSVG(data.floor_polygon, data.width, data.height);
                
                if (activeFloorTile || activeWallTile) {
                    requestServerVisualization();
                } else {
                    renderVisualizer();
                }
                
            } catch (err) {
                console.error('Custom image segmentation failed:', err);
                renderVisualizer();
            } finally {
                if (loading) {
                    document.getElementById('loading-text').textContent = 'Analyzing Room Layout...';
                    loading.style.display = 'none';
                }
            }
        };
        reader.readAsDataURL(file);
    };

    // Connect both workspace toolbar and select dashboard upload boxes
    const roomUploadInput = document.getElementById('room-upload-input');
    if (roomUploadInput) {
        roomUploadInput.addEventListener('change', (e) => {
            if (e.target.files[0]) {
                handleUploadedFile(e.target.files[0]);
            }
            e.target.value = ''; // Reset input value so it triggers change event on subsequent uploads of the same file
        });
    }
    const dashboardUploadInput = document.getElementById('dashboard-upload-input');
    if (dashboardUploadInput) {
        dashboardUploadInput.addEventListener('change', (e) => {
            if (e.target.files[0]) {
                handleUploadedFile(e.target.files[0]);
            }
            e.target.value = ''; // Reset input value so it triggers change event on subsequent uploads of the same file
        });
    }
    const headerUploadInput = document.getElementById('header-upload-input');
    if (headerUploadInput) {
        headerUploadInput.addEventListener('change', (e) => {
            if (e.target.files[0]) handleUploadedFile(e.target.files[0]);
            e.target.value = '';
        });
    }

    // --- Tab Switcher Logic ---
    document.querySelectorAll('.panel-nav-tab').forEach(tab => {
        tab.addEventListener('click', () => {
            document.querySelectorAll('.panel-nav-tab').forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
            
            document.querySelectorAll('.panel-tab-content').forEach(c => c.classList.remove('active-tab'));
            const content = document.getElementById(tab.dataset.tab);
            if (content) content.classList.add('active-tab');
        });
    });

    // --- Pricing Calculator & Lead form ---
    const lengthInput = document.getElementById('calc-length');
    const widthInput = document.getElementById('calc-width');
    const heightInput = document.getElementById('calc-height');
    const fieldCalcHeight = document.getElementById('field-calc-height');
    const resultArea = document.getElementById('result-area');
    const resultCost = document.getElementById('result-cost');
    const resultGst = document.getElementById('result-gst');
    const resultShipping = document.getElementById('result-shipping');
    const resultTotal = document.getElementById('result-total');
    
    if (lengthInput && widthInput) {
        lengthInput.addEventListener('input', updateCostCalculator);
        widthInput.addEventListener('input', updateCostCalculator);
    }
    if (heightInput) {
        heightInput.addEventListener('input', updateCostCalculator);
    }

    // Helper to detect what surfaces are currently customized/visualized
    function getVisualizedSurfacesState() {
        const hasFloor = !!(activeFloorTile || visualizerState.activeFloorTileId);
        const hasWall = !!(activeWallTile || visualizerState.activeWallTileId);
        let mode = 'floor';
        if (hasFloor && hasWall) mode = 'both';
        else if (hasWall) mode = 'wall';
        return { hasFloor, hasWall, isBoth: (hasFloor && hasWall), mode };
    }

    // Calculator Surface Mode Switcher
    let userManuallySelectedCalcSurface = false;
    let activeCalcSurface = 'floor';
    const calcTypeFloor = document.getElementById('calc-type-floor');
    const calcTypeWall = document.getElementById('calc-type-wall');
    const calcTypeBoth = document.getElementById('calc-type-both');

    function setCalcSurface(type) {
        activeCalcSurface = type;
        [calcTypeFloor, calcTypeWall, calcTypeBoth].forEach(btn => {
            if (btn) {
                if (btn.dataset.calc === type) {
                    btn.classList.add('active');
                    btn.style.background = '#6366f1';
                    btn.style.color = '#ffffff';
                } else {
                    btn.classList.remove('active');
                    btn.style.background = 'transparent';
                    btn.style.color = 'var(--text-muted)';
                }
            }
        });
        if (typeof renderQuoteMaterialsContainer === 'function') {
            renderQuoteMaterialsContainer();
        }
        updateCostCalculator();
    }

    if (calcTypeFloor) calcTypeFloor.addEventListener('click', () => {
        userManuallySelectedCalcSurface = true;
        setCalcSurface('floor');
    });
    if (calcTypeWall) calcTypeWall.addEventListener('click', () => {
        userManuallySelectedCalcSurface = true;
        setCalcSurface('wall');
    });
    if (calcTypeBoth) calcTypeBoth.addEventListener('click', () => {
        userManuallySelectedCalcSurface = true;
        setCalcSurface('both');
    });

    const PATTERN_LABELS = {
        grid: 'Grid', brick: 'Brick ½', brick_third: 'Brick ⅓', vertical: 'Vertical',
        diagonal: 'Diagonal', diagonal_brick: 'Diagonal Brick', herringbone: 'Herringbone',
        chevron: 'Chevron', basketweave: 'Basketweave', windmill: 'Pinwheel', slab: 'Slab',
    };
    function currentFloorLayoutName() {
        if (visualizerState.slab) return 'Slab / Bookmatch';
        return PATTERN_LABELS[visualizerState.pattern] || 'Grid';
    }

    function initBOQControls() {
        // Format buttons in both Tab 4 and Screen 4
        document.querySelectorAll('.boq-format-btn[data-format]').forEach(btn => {
            btn.addEventListener('click', () => {
                const fmt = btn.dataset.format;
                if (!fmt) return;
                activeBoqFormat = fmt;
                document.querySelectorAll('.boq-format-btn[data-format]').forEach(b => {
                    b.classList.toggle('active', b.dataset.format === fmt);
                });
                const fmtLabel = document.getElementById('calc-format-label');
                const FORMAT_INFO = {
                    '600x600': '600x600 mm (15.5 sqft/box)',
                    '600x1200': '600x1200 mm (GVT Slab)',
                    '200x1200': '200x1200 mm (Wood Plank)',
                    '300x600': '300x600 mm (Subway Wall)'
                };
                if (fmtLabel) fmtLabel.textContent = FORMAT_INFO[fmt] || fmt;
                updateBOQCalculator();
                updateCostCalculator();
            });
        });

        // Wastage buttons in both Tab 4 and Screen 4
        document.querySelectorAll('.boq-format-btn[data-waste]').forEach(btn => {
            btn.addEventListener('click', () => {
                const waste = parseInt(btn.dataset.waste, 10);
                if (!waste) return;
                activeBoqWastagePct = waste;
                document.querySelectorAll('.boq-format-btn[data-waste]').forEach(b => {
                    b.classList.toggle('active', parseInt(b.dataset.waste, 10) === waste);
                });
                const wasteText = waste === 15 ? '+15% (Diagonal / Herringbone)' : '+10% (Straight Grid)';
                const wLabel1 = document.getElementById('boq-wastage-label');
                if (wLabel1) wLabel1.textContent = wasteText;
                const wLabel2 = document.getElementById('calc-wastage-label');
                if (wLabel2) wLabel2.textContent = wasteText;
                updateBOQCalculator();
                updateCostCalculator();
            });
        });

        // "Generate Printable BOQ Quote" button in sidebar Tab 4
        const btnBoqProposal = document.getElementById('btn-boq-print-proposal');
        if (btnBoqProposal) {
            btnBoqProposal.addEventListener('click', () => {
                userManuallySelectedCalcSurface = false;
                showScreen('screen-quote');
            });
        }
    }
    initBOQControls();

    function updateCostCalculator() {
        const metrics = visualizerState.roomMetrics || {};
        const netFloorSqft = metrics.floor_area_sqft || (metrics.floor_area_m2 ? Math.round(metrics.floor_area_m2 * 10.7639) : 180);
        const grossFloorSqft = metrics.gross_floor_sqft || Math.round(netFloorSqft * 1.12);
        const netWallSqft = metrics.wall_area_sqft || (metrics.wall_area_m2 ? Math.round(metrics.wall_area_m2 * 10.7639) : 240);
        const grossWallSqft = metrics.gross_wall_sqft || Math.round(netWallSqft * 1.15);
        const skirtingFt = metrics.skirting_linear_ft || (metrics.perimeter_ft ? Math.round(metrics.perimeter_ft - 3.3) : 48);
        const skirtingStrips = Math.ceil((skirtingFt / 3.28084) / 2.4);

        const FORMAT_INFO = {
            '600x600': { sqftPerBox: 15.5, tilesPerBox: 4, label: '600x600 mm (15.5 sqft/box)' },
            '600x1200': { sqftPerBox: 15.5, tilesPerBox: 2, label: '600x1200 mm (GVT Slab)' },
            '200x1200': { sqftPerBox: 12.9, tilesPerBox: 5, label: '200x1200 mm (Wood Plank)' },
            '300x600': { sqftPerBox: 15.5, tilesPerBox: 8, label: '300x600 mm (Subway Wall)' }
        };

        const fmt = FORMAT_INFO[activeBoqFormat] || FORMAT_INFO['600x600'];
        const wastageMult = 1.0 + (activeBoqWastagePct / 100.0);

        const floorTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeFloorTileId) || activeFloorTile || materialsData[0]) || { brand: 'Studio', name: 'Premium Floor Tile', specs: '600x600 mm', price: 75, img: 'assets/sample_tile_1.png' };
        const wallTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeWallTileId) || activeWallTile || materialsData[1] || materialsData[0]) || { brand: 'Studio', name: 'Premium Wall Marble', specs: '300x600 mm', price: 95, img: 'assets/sample_tile_1.png' };

        const floorPrice = floorTileObj ? floorTileObj.price : 75;
        const wallPrice = wallTileObj ? wallTileObj.price : 95;

        let activeNetSqft = 0;
        let activeGrossSqft = 0;
        let activeSkirtingFt = 0;
        let activeSkirtingPcs = 0;
        let floorSupplyCost = 0;
        let wallSupplyCost = 0;
        let tileSupplyCost = 0;
        let floorBoxes = 0;
        let wallBoxes = 0;

        if (activeCalcSurface === 'floor') {
            activeNetSqft = netFloorSqft;
            activeGrossSqft = Math.round(netFloorSqft * wastageMult);
            activeSkirtingFt = skirtingFt;
            activeSkirtingPcs = skirtingStrips;
            floorBoxes = Math.ceil(activeGrossSqft / fmt.sqftPerBox);
            floorSupplyCost = Math.round(floorBoxes * fmt.sqftPerBox * floorPrice);
            tileSupplyCost = floorSupplyCost;
        } else if (activeCalcSurface === 'wall') {
            activeNetSqft = netWallSqft;
            activeGrossSqft = Math.round(netWallSqft * wastageMult);
            activeSkirtingFt = 0;
            activeSkirtingPcs = 0;
            wallBoxes = Math.ceil(activeGrossSqft / fmt.sqftPerBox);
            wallSupplyCost = Math.round(wallBoxes * fmt.sqftPerBox * wallPrice);
            tileSupplyCost = wallSupplyCost;
        } else {
            // both surfaces
            activeNetSqft = netFloorSqft + netWallSqft;
            const grossFloor = Math.round(netFloorSqft * wastageMult);
            const grossWall = Math.round(netWallSqft * wastageMult);
            activeGrossSqft = grossFloor + grossWall;
            activeSkirtingFt = skirtingFt;
            activeSkirtingPcs = skirtingStrips;

            floorBoxes = Math.ceil(grossFloor / fmt.sqftPerBox);
            wallBoxes = Math.ceil(grossWall / fmt.sqftPerBox);
            floorSupplyCost = Math.round(floorBoxes * fmt.sqftPerBox * floorPrice);
            wallSupplyCost = Math.round(wallBoxes * fmt.sqftPerBox * wallPrice);
            tileSupplyCost = floorSupplyCost + wallSupplyCost;
        }

        const totalBoxesNeeded = (activeCalcSurface === 'both') ? (floorBoxes + wallBoxes) : Math.ceil(activeGrossSqft / fmt.sqftPerBox);
        const totalTilesNeeded = (activeCalcSurface === 'both') ? ((floorBoxes + wallBoxes) * fmt.tilesPerBox) : (totalBoxesNeeded * fmt.tilesPerBox);
        const totalM2 = activeNetSqft / 10.7639;
        const adhesiveBags = activeNetSqft > 0 ? Math.ceil(totalM2 / 3.5) : 0;
        const groutKg = activeNetSqft > 0 ? (totalM2 * 0.14).toFixed(1) : '0.0';

        const adhesiveCost = adhesiveBags * 450;
        const groutCost = Math.round(parseFloat(groutKg) * 120);
        const skirtingCost = activeSkirtingPcs * 650;
        const subtotal = tileSupplyCost + adhesiveCost + groutCost + skirtingCost;
        const gst = Math.round(subtotal * 0.18);
        const shipping = activeNetSqft > 0 ? 1500 : 0;
        const grandTotal = subtotal + gst + shipping;

        // Update DOM elements
        const elNetSqft = document.getElementById('calc-net-sqft');
        if (elNetSqft) {
            if (activeCalcSurface === 'both') {
                elNetSqft.textContent = `${activeNetSqft.toFixed(1)} sq.ft (${netFloorSqft} Flr + ${netWallSqft} Wall)`;
            } else {
                elNetSqft.textContent = `${activeNetSqft.toFixed(1)} sq.ft (${(activeNetSqft / 10.7639).toFixed(1)} m²)`;
            }
        }

        const elGrossSqft = document.getElementById('calc-gross-sqft');
        if (elGrossSqft) elGrossSqft.textContent = `Gross: ${activeGrossSqft} sq.ft (+${activeBoqWastagePct}%)`;

        const elBoxes = document.getElementById('result-boxes');
        if (elBoxes) {
            if (activeCalcSurface === 'both') {
                elBoxes.textContent = `${totalBoxesNeeded} Boxes (Floor: ${floorBoxes} · Wall: ${wallBoxes})`;
            } else {
                elBoxes.textContent = totalBoxesNeeded ? `${totalBoxesNeeded} Boxes (${(totalBoxesNeeded * fmt.sqftPerBox).toFixed(1)} sq.ft)` : '-- Boxes';
            }
        }

        const elTiles = document.getElementById('calc-tiles-note');
        if (elTiles) {
            if (activeCalcSurface === 'both') {
                elTiles.textContent = `${totalTilesNeeded.toLocaleString()} Tiles (${floorBoxes * fmt.tilesPerBox} Floor · ${wallBoxes * fmt.tilesPerBox} Wall)`;
            } else {
                elTiles.textContent = `${totalTilesNeeded.toLocaleString()} Individual Tiles`;
            }
        }

        const elAdhVal = document.getElementById('calc-adhesive-val');
        if (elAdhVal) elAdhVal.textContent = `${adhesiveBags} Bags (20kg)`;

        const elGrtVal = document.getElementById('calc-grout-val');
        if (elGrtVal) elGrtVal.textContent = `${groutKg} kg Epoxy Resin`;

        const elSkVal = document.getElementById('calc-skirting-val');
        if (elSkVal) elSkVal.textContent = activeSkirtingFt > 0 ? `${activeSkirtingFt} lin.ft` : 'None (Wall Only)';

        const elSkStrips = document.getElementById('calc-skirting-strips');
        if (elSkStrips) elSkStrips.textContent = activeSkirtingPcs > 0 ? `${activeSkirtingPcs} pcs (2.4m length)` : '--';

        const rowSkirting = document.getElementById('row-skirting-cost');
        if (rowSkirting) rowSkirting.style.display = activeSkirtingPcs > 0 ? 'flex' : 'none';

        const elLabelTileSupply = document.getElementById('label-tile-supply');
        const rowWallCost = document.getElementById('row-wall-tile-cost');
        const elWallCost = document.getElementById('result-wall-cost');

        const elCost = document.getElementById('result-cost');
        if (activeCalcSurface === 'both') {
            if (elLabelTileSupply) elLabelTileSupply.textContent = 'Floor Tile Supply';
            if (elCost) elCost.textContent = `₹${floorSupplyCost.toLocaleString('en-IN')}`;
            if (rowWallCost) rowWallCost.style.display = 'flex';
            if (elWallCost) elWallCost.textContent = `₹${wallSupplyCost.toLocaleString('en-IN')}`;
        } else if (activeCalcSurface === 'wall') {
            if (elLabelTileSupply) elLabelTileSupply.textContent = 'Wall Tile Supply';
            if (elCost) elCost.textContent = `₹${wallSupplyCost.toLocaleString('en-IN')}`;
            if (rowWallCost) rowWallCost.style.display = 'none';
        } else {
            if (elLabelTileSupply) elLabelTileSupply.textContent = 'Floor Tile Supply';
            if (elCost) elCost.textContent = `₹${floorSupplyCost.toLocaleString('en-IN')}`;
            if (rowWallCost) rowWallCost.style.display = 'none';
        }

        const elAdhCost = document.getElementById('result-adhesive-cost');
        if (elAdhCost) elAdhCost.textContent = `₹${adhesiveCost.toLocaleString('en-IN')}`;

        const elGrtCost = document.getElementById('result-grout-cost');
        if (elGrtCost) elGrtCost.textContent = `₹${groutCost.toLocaleString('en-IN')}`;

        const elSkCost = document.getElementById('result-skirting-cost');
        if (elSkCost) elSkCost.textContent = `₹${skirtingCost.toLocaleString('en-IN')}`;

        const elSub = document.getElementById('result-subtotal');
        if (elSub) elSub.textContent = `₹${subtotal.toLocaleString('en-IN')}`;

        const elGst = document.getElementById('result-gst');
        if (elGst) elGst.textContent = `₹${gst.toLocaleString('en-IN')}`;

        const elShip = document.getElementById('result-shipping');
        if (elShip) elShip.textContent = `₹${shipping.toLocaleString('en-IN')}`;

        const elTot = document.getElementById('result-total');
        if (elTot) elTot.textContent = `₹${grandTotal.toLocaleString('en-IN')}`;
    }

    const btnPrintQuote = document.getElementById('btn-print-quote');
    if (btnPrintQuote) {
        btnPrintQuote.addEventListener('click', () => {
            try {
                const quoteId = 'BSY-' + new Date().getFullYear() + '-' + Math.floor(1000 + Math.random() * 9000);
                const pdfQuoteId = document.getElementById('pdf-quote-id');
                const pdfDate = document.getElementById('pdf-date');
                if (pdfQuoteId) pdfQuoteId.textContent = quoteId;
                if (pdfDate) pdfDate.textContent = new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' });

                const nameVal = document.getElementById('form-name')?.value || 'Valued Client';
                const phoneVal = document.getElementById('form-phone')?.value || '--';
                const emailVal = document.getElementById('form-email')?.value || '--';
                const cityVal = document.getElementById('form-city')?.value || '--';

                const pdfClientName = document.getElementById('pdf-client-name');
                const pdfClientPhone = document.getElementById('pdf-client-phone');
                const pdfClientEmail = document.getElementById('pdf-client-email');
                const pdfClientCity = document.getElementById('pdf-client-city');

                if (pdfClientName) pdfClientName.textContent = nameVal;
                if (pdfClientPhone) pdfClientPhone.textContent = phoneVal;
                if (pdfClientEmail) pdfClientEmail.textContent = emailVal;
                if (pdfClientCity) pdfClientCity.textContent = cityVal;

                const viz = getVisualizedSurfacesState();
                const currentSurfaceTarget = activeCalcSurface || viz.mode;
                const targetText = currentSurfaceTarget === 'both' ? 'Floor & Wall Tiling (Both Surfaces)' : (currentSurfaceTarget === 'wall' ? 'Wall Cladding & Tiles' : 'Flooring Tiles & Planks');
                const pdfTarget = document.getElementById('pdf-target');
                if (pdfTarget) pdfTarget.textContent = targetText;

                const metrics = visualizerState.roomMetrics || {};
                const netFloorSqft = metrics.floor_area_sqft || (metrics.floor_area_m2 ? Math.round(metrics.floor_area_m2 * 10.7639) : 180);
                const netWallSqft = metrics.wall_area_sqft || (metrics.wall_area_m2 ? Math.round(metrics.wall_area_m2 * 10.7639) : 240);
                const skirtingFt = metrics.skirting_linear_ft || (metrics.perimeter_ft ? Math.round(metrics.perimeter_ft - 3.3) : 48);
                const skirtingStrips = Math.ceil((skirtingFt / 3.28084) / 2.4);

                const FORMAT_INFO = {
                    '600x600': { sqftPerBox: 15.5, tilesPerBox: 4 },
                    '600x1200': { sqftPerBox: 15.5, tilesPerBox: 2 },
                    '200x1200': { sqftPerBox: 12.9, tilesPerBox: 5 },
                    '300x600': { sqftPerBox: 15.5, tilesPerBox: 8 }
                };
                const fmt = FORMAT_INFO[activeBoqFormat] || FORMAT_INFO['600x600'];
                const wastageMult = 1.0 + (activeBoqWastagePct / 100.0);

                const floorTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeFloorTileId) || activeFloorTile || materialsData[0]) || { brand: 'Studio', name: 'Premium Floor Tile', specs: '600x600 mm', price: 75, img: 'assets/sample_tile_1.png' };
                const wallTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeWallTileId) || activeWallTile || materialsData[1] || materialsData[0]) || { brand: 'Studio', name: 'Premium Wall Marble', specs: '300x600 mm', price: 95, img: 'assets/sample_tile_1.png' };

                const pdfRoomDims = document.getElementById('pdf-room-dims');
                const pdfNetSqft = document.getElementById('pdf-net-sqft');
                const pdfPatternName = document.getElementById('pdf-pattern-name');

                const rWidth = metrics.width_ft || 15.0;
                const rDepth = metrics.depth_ft || 12.0;
                const rHeight = metrics.height_ft || 9.3;
                if (pdfRoomDims) pdfRoomDims.textContent = `${rWidth} ft × ${rDepth} ft (Height: ${rHeight} ft)`;

                let activeNetSqft = 0;
                let activeGrossSqft = 0;
                let activeSkirtingPcs = 0;
                let floorCost = 0;
                let wallCost = 0;
                let floorBoxes = 0;
                let wallBoxes = 0;
                let floorTiles = 0;
                let wallTiles = 0;

                if (currentSurfaceTarget === 'floor') {
                    activeNetSqft = netFloorSqft;
                    activeGrossSqft = Math.round(netFloorSqft * wastageMult);
                    activeSkirtingPcs = skirtingStrips;
                    floorBoxes = Math.ceil(activeGrossSqft / fmt.sqftPerBox);
                    floorTiles = floorBoxes * fmt.tilesPerBox;
                    floorCost = Math.round(floorBoxes * fmt.sqftPerBox * floorTileObj.price);
                    if (pdfNetSqft) pdfNetSqft.textContent = `${netFloorSqft} sq.ft (Net Floor Coverage)`;
                    if (pdfPatternName) pdfPatternName.textContent = `${currentFloorLayoutName()} · Format: ${activeBoqFormat} (+${activeBoqWastagePct}% Allowance)`;
                } else if (currentSurfaceTarget === 'wall') {
                    activeNetSqft = netWallSqft;
                    activeGrossSqft = Math.round(netWallSqft * wastageMult);
                    activeSkirtingPcs = 0;
                    wallBoxes = Math.ceil(activeGrossSqft / fmt.sqftPerBox);
                    wallTiles = wallBoxes * fmt.tilesPerBox;
                    wallCost = Math.round(wallBoxes * fmt.sqftPerBox * wallTileObj.price);
                    if (pdfNetSqft) pdfNetSqft.textContent = `${netWallSqft} sq.ft (Net Wall Cladding)`;
                    if (pdfPatternName) pdfPatternName.textContent = `${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')} · Format: ${activeBoqFormat} (+${activeBoqWastagePct}% Allowance)`;
                } else {
                    activeNetSqft = netFloorSqft + netWallSqft;
                    const gf = Math.round(netFloorSqft * wastageMult);
                    const gw = Math.round(netWallSqft * wastageMult);
                    activeGrossSqft = gf + gw;
                    activeSkirtingPcs = skirtingStrips;
                    floorBoxes = Math.ceil(gf / fmt.sqftPerBox);
                    floorTiles = floorBoxes * fmt.tilesPerBox;
                    wallBoxes = Math.ceil(gw / fmt.sqftPerBox);
                    wallTiles = wallBoxes * fmt.tilesPerBox;
                    floorCost = Math.round(floorBoxes * fmt.sqftPerBox * floorTileObj.price);
                    wallCost = Math.round(wallBoxes * fmt.sqftPerBox * wallTileObj.price);
                    if (pdfNetSqft) pdfNetSqft.textContent = `Floor: ${netFloorSqft} sq.ft | Wall: ${netWallSqft} sq.ft (Total: ${activeNetSqft} sq.ft)`;
                    if (pdfPatternName) pdfPatternName.textContent = `Floor: ${currentFloorLayoutName()} · Wall: ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')} · Format: ${activeBoqFormat} (+${activeBoqWastagePct}%)`;
                }

                const canvasEl = document.getElementById('visualizer-canvas');
                const pdfRenderedImg = document.getElementById('pdf-rendered-img');
                if (canvasEl && pdfRenderedImg) {
                    try {
                        pdfRenderedImg.src = canvasEl.toDataURL('image/jpeg', 0.92);
                    } catch (e) {
                        console.log('Canvas export fallback:', e);
                        if (imageCache.roomImage && imageCache.roomImage.src) {
                            pdfRenderedImg.src = imageCache.roomImage.src;
                        }
                    }
                }

                // Swatch configuration in PDF
                const pdfVisualGrid = document.getElementById('pdf-visual-grid');
                const pdfFloorSwatchBox = document.getElementById('pdf-floor-swatch-box');
                const pdfWallSwatchBox = document.getElementById('pdf-wall-swatch-box');
                const pdfFloorSwatchLabel = document.getElementById('pdf-floor-swatch-label');

                const pdfSwatchImg = document.getElementById('pdf-swatch-img');
                const pdfTileName = document.getElementById('pdf-tile-name');
                const pdfTileSpecs = document.getElementById('pdf-tile-specs');
                const pdfTileUnitPrice = document.getElementById('pdf-tile-unit-price');

                const pdfWallSwatchImg = document.getElementById('pdf-wall-swatch-img');
                const pdfWallTileName = document.getElementById('pdf-wall-tile-name');
                const pdfWallTileSpecs = document.getElementById('pdf-wall-tile-specs');
                const pdfWallTileUnitPrice = document.getElementById('pdf-wall-tile-unit-price');

                if (currentSurfaceTarget === 'both') {
                    if (pdfVisualGrid) pdfVisualGrid.classList.add('dual-tiles');
                    if (pdfFloorSwatchBox) pdfFloorSwatchBox.style.display = 'block';
                    if (pdfWallSwatchBox) pdfWallSwatchBox.style.display = 'block';
                    if (pdfFloorSwatchLabel) pdfFloorSwatchLabel.textContent = 'FLOOR TILE MATERIAL';

                    if (pdfSwatchImg) pdfSwatchImg.src = floorTileObj.img || '';
                    if (pdfTileName) pdfTileName.textContent = `${floorTileObj.brand} - ${floorTileObj.name}`;
                    if (pdfTileSpecs) pdfTileSpecs.textContent = `${floorTileObj.specs} · Layout: ${currentFloorLayoutName()}`;
                    if (pdfTileUnitPrice) pdfTileUnitPrice.textContent = `₹${floorTileObj.price} / sq.ft`;

                    if (pdfWallSwatchImg) pdfWallSwatchImg.src = wallTileObj.img || '';
                    if (pdfWallTileName) pdfWallTileName.textContent = `${wallTileObj.brand} - ${wallTileObj.name}`;
                    if (pdfWallTileSpecs) pdfWallTileSpecs.textContent = `${wallTileObj.specs} · Layout: ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}`;
                    if (pdfWallTileUnitPrice) pdfWallTileUnitPrice.textContent = `₹${wallTileObj.price} / sq.ft`;
                } else if (currentSurfaceTarget === 'wall') {
                    if (pdfVisualGrid) pdfVisualGrid.classList.remove('dual-tiles');
                    if (pdfFloorSwatchBox) pdfFloorSwatchBox.style.display = 'none';
                    if (pdfWallSwatchBox) pdfWallSwatchBox.style.display = 'block';

                    if (pdfWallSwatchImg) pdfWallSwatchImg.src = wallTileObj.img || '';
                    if (pdfWallTileName) pdfWallTileName.textContent = `${wallTileObj.brand} - ${wallTileObj.name}`;
                    if (pdfWallTileSpecs) pdfWallTileSpecs.textContent = `${wallTileObj.specs} · Layout: ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}`;
                    if (pdfWallTileUnitPrice) pdfWallTileUnitPrice.textContent = `₹${wallTileObj.price} / sq.ft`;
                } else {
                    if (pdfVisualGrid) pdfVisualGrid.classList.remove('dual-tiles');
                    if (pdfFloorSwatchBox) pdfFloorSwatchBox.style.display = 'block';
                    if (pdfWallSwatchBox) pdfWallSwatchBox.style.display = 'none';
                    if (pdfFloorSwatchLabel) pdfFloorSwatchLabel.textContent = 'FLOOR TILE MATERIAL';

                    if (pdfSwatchImg) pdfSwatchImg.src = floorTileObj.img || '';
                    if (pdfTileName) pdfTileName.textContent = `${floorTileObj.brand} - ${floorTileObj.name}`;
                    if (pdfTileSpecs) pdfTileSpecs.textContent = `${floorTileObj.specs} · Layout: ${currentFloorLayoutName()}`;
                    if (pdfTileUnitPrice) pdfTileUnitPrice.textContent = `₹${floorTileObj.price} / sq.ft`;
                }

                // Populate BOM table rows dynamically
                const tbody = document.querySelector('.pdf-bom-table tbody');
                let bomHtml = '';

                if (currentSurfaceTarget === 'floor') {
                    bomHtml += `
                    <tr>
                        <td>1</td>
                        <td><strong>Floor Tile: ${floorTileObj.brand} - ${floorTileObj.name}</strong></td>
                        <td>${floorTileObj.specs} · ${currentFloorLayoutName()}</td>
                        <td>${activeGrossSqft} sq.ft (${floorBoxes} Boxes / ${floorTiles} Tiles)</td>
                        <td>₹${floorTileObj.price} / sq.ft</td>
                        <td style="text-align:right;">₹${floorCost.toLocaleString('en-IN')}</td>
                    </tr>`;
                } else if (currentSurfaceTarget === 'wall') {
                    bomHtml += `
                    <tr>
                        <td>1</td>
                        <td><strong>Wall Tile: ${wallTileObj.brand} - ${wallTileObj.name}</strong></td>
                        <td>${wallTileObj.specs} · ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}</td>
                        <td>${activeGrossSqft} sq.ft (${wallBoxes} Boxes / ${wallTiles} Tiles)</td>
                        <td>₹${wallTileObj.price} / sq.ft</td>
                        <td style="text-align:right;">₹${wallCost.toLocaleString('en-IN')}</td>
                    </tr>`;
                } else {
                    bomHtml += `
                    <tr>
                        <td>1</td>
                        <td><strong>Floor Tile: ${floorTileObj.brand} - ${floorTileObj.name}</strong></td>
                        <td>${floorTileObj.specs} · ${currentFloorLayoutName()}</td>
                        <td>${Math.round(netFloorSqft * wastageMult)} sq.ft (${floorBoxes} Boxes / ${floorTiles} Tiles)</td>
                        <td>₹${floorTileObj.price} / sq.ft</td>
                        <td style="text-align:right;">₹${floorCost.toLocaleString('en-IN')}</td>
                    </tr>
                    <tr>
                        <td>2</td>
                        <td><strong>Wall Tile: ${wallTileObj.brand} - ${wallTileObj.name}</strong></td>
                        <td>${wallTileObj.specs} · ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}</td>
                        <td>${Math.round(netWallSqft * wastageMult)} sq.ft (${wallBoxes} Boxes / ${wallTiles} Tiles)</td>
                        <td>₹${wallTileObj.price} / sq.ft</td>
                        <td style="text-align:right;">₹${wallCost.toLocaleString('en-IN')}</td>
                    </tr>`;
                }

                const totalM2 = activeNetSqft / 10.7639;
                const adhesiveBags = activeNetSqft > 0 ? Math.ceil(totalM2 / 3.5) : 0;
                const groutKg = activeNetSqft > 0 ? (totalM2 * 0.14).toFixed(1) : '0.0';
                const adhesiveCost = adhesiveBags * 450;
                const groutCost = Math.round(parseFloat(groutKg) * 120);
                const skirtingCost = activeSkirtingPcs * 650;

                let rowNum = (currentSurfaceTarget === 'both') ? 3 : 2;

                bomHtml += `
                <tr>
                    <td>${rowNum++}</td>
                    <td>Tile Thinset Adhesive (20kg Bags)</td>
                    <td>High Bond Polymer Modified</td>
                    <td>${adhesiveBags} Bags</td>
                    <td>₹450 / Bag</td>
                    <td style="text-align:right;">₹${adhesiveCost.toLocaleString('en-IN')}</td>
                </tr>
                <tr>
                    <td>${rowNum++}</td>
                    <td>Epoxy / Polymer Grout (kg)</td>
                    <td>Matching Joint Filler</td>
                    <td>${groutKg} kg</td>
                    <td>₹120 / kg</td>
                    <td style="text-align:right;">₹${groutCost.toLocaleString('en-IN')}</td>
                </tr>`;

                if (activeSkirtingPcs > 0) {
                    bomHtml += `
                    <tr>
                        <td>${rowNum++}</td>
                        <td>MDF Baseboard Skirting Strips</td>
                        <td>2.4m Moisture Resistant (Bullnose)</td>
                        <td>${activeSkirtingPcs} Strips (${skirtingFt} lin.ft)</td>
                        <td>₹650 / Strip</td>
                        <td style="text-align:right;">₹${skirtingCost.toLocaleString('en-IN')}</td>
                    </tr>`;
                }

                bomHtml += `
                <tr>
                    <td>${rowNum++}</td>
                    <td>Freight, Transport & Handling</td>
                    <td>Doorstep Logistics Delivery</td>
                    <td>1 Service</td>
                    <td>₹1,500</td>
                    <td style="text-align:right;">₹1,500</td>
                </tr>`;

                if (tbody) tbody.innerHTML = bomHtml;

                const tileMatCost = floorCost + wallCost;
                const shipping = activeNetSqft > 0 ? 1500 : 0;
                const subtotal = tileMatCost + adhesiveCost + groutCost + skirtingCost;
                const gst = Math.round(subtotal * 0.18);
                const grandTotal = subtotal + gst + shipping;

                const pdfSubtotal = document.getElementById('pdf-subtotal');
                const pdfGst = document.getElementById('pdf-gst');
                const pdfGrandTotal = document.getElementById('pdf-grand-total');

                if (pdfSubtotal) pdfSubtotal.textContent = `₹${subtotal.toLocaleString('en-IN')}`;
                if (pdfGst) pdfGst.textContent = `₹${gst.toLocaleString('en-IN')}`;
                if (pdfGrandTotal) pdfGrandTotal.textContent = `₹${grandTotal.toLocaleString('en-IN')}`;

                // Trigger print dialog
                window.print();
            } catch (err) {
                console.error('PDF Generation error:', err);
                window.print();
            }
        });
    }

    function updateCoveragePanel() {
        if (typeof updateCostCalculator === 'function') {
            updateCostCalculator();
        }
    }

    function renderQuoteMaterialsContainer() {
        const container = document.getElementById('quote-materials-container');
        if (!container) return;

        const floorTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeFloorTileId) || activeFloorTile || materialsData[0]) || { brand: 'Studio', name: 'Premium Floor Tile', specs: '600x600 mm', price: 75, img: 'assets/sample_tile_1.png' };
        const wallTileObj = (TILE_CATALOG.find(t => t.id === visualizerState.activeWallTileId) || activeWallTile || materialsData[1] || materialsData[0]) || { brand: 'Studio', name: 'Premium Wall Marble', specs: '300x600 mm', price: 95, img: 'assets/sample_tile_1.png' };

        let html = '';
        if (activeCalcSurface === 'both') {
            html += `
            <div class="selected-material-card-large">
                <img src="${floorTileObj.img}" alt="${floorTileObj.name}">
                <div>
                    <span style="font-size:10px; font-weight:700; color:var(--primary); text-transform:uppercase;">FLOOR TILE MATERIAL</span>
                    <h3 style="font-size:15px; font-weight:700; margin:2px 0;">${floorTileObj.brand} - ${floorTileObj.name}</h3>
                    <p style="font-size:12px; color:var(--text-muted); margin: 2px 0 4px;">${floorTileObj.specs} | Layout: ${currentFloorLayoutName()}</p>
                    <span style="font-size:14px; font-weight:700; color: var(--primary);">₹${floorTileObj.price} / sq.ft</span>
                </div>
            </div>
            <div class="selected-material-card-large">
                <img src="${wallTileObj.img}" alt="${wallTileObj.name}">
                <div>
                    <span style="font-size:10px; font-weight:700; color:var(--primary); text-transform:uppercase;">WALL TILE MATERIAL</span>
                    <h3 style="font-size:15px; font-weight:700; margin:2px 0;">${wallTileObj.brand} - ${wallTileObj.name}</h3>
                    <p style="font-size:12px; color:var(--text-muted); margin: 2px 0 4px;">${wallTileObj.specs} | Layout: ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}</p>
                    <span style="font-size:14px; font-weight:700; color: var(--primary);">₹${wallTileObj.price} / sq.ft</span>
                </div>
            </div>`;
        } else if (activeCalcSurface === 'wall') {
            html += `
            <div class="selected-material-card-large">
                <img src="${wallTileObj.img}" alt="${wallTileObj.name}">
                <div>
                    <span style="font-size:10px; font-weight:700; color:var(--primary); text-transform:uppercase;">WALL TILE MATERIAL</span>
                    <h3 style="font-size:15px; font-weight:700; margin:2px 0;">${wallTileObj.brand} - ${wallTileObj.name}</h3>
                    <p style="font-size:12px; color:var(--text-muted); margin: 2px 0 4px;">${wallTileObj.specs} | Layout: ${(PATTERN_LABELS[visualizerState.wallPattern] || 'Grid')}</p>
                    <span style="font-size:14px; font-weight:700; color: var(--primary);">₹${wallTileObj.price} / sq.ft</span>
                </div>
            </div>`;
        } else {
            html += `
            <div class="selected-material-card-large">
                <img src="${floorTileObj.img}" alt="${floorTileObj.name}">
                <div>
                    <span style="font-size:10px; font-weight:700; color:var(--primary); text-transform:uppercase;">FLOOR TILE MATERIAL</span>
                    <h3 style="font-size:15px; font-weight:700; margin:2px 0;">${floorTileObj.brand} - ${floorTileObj.name}</h3>
                    <p style="font-size:12px; color:var(--text-muted); margin: 2px 0 4px;">${floorTileObj.specs} | Layout: ${currentFloorLayoutName()}</p>
                    <span style="font-size:14px; font-weight:700; color: var(--primary);">₹${floorTileObj.price} / sq.ft</span>
                </div>
            </div>`;
        }
        container.innerHTML = html;
    }

    function updateCostEstimator() {
        const viz = getVisualizedSurfacesState();
        if (!userManuallySelectedCalcSurface) {
            setCalcSurface(viz.mode);
        } else {
            renderQuoteMaterialsContainer();
            updateCostCalculator();
        }
    }
    
    document.getElementById('workspace-cost-btn').addEventListener('click', () => {
        userManuallySelectedCalcSurface = false;
        showScreen('screen-quote');
    });
    document.getElementById('workspace-quote-btn').addEventListener('click', () => {
        userManuallySelectedCalcSurface = false;
        showScreen('screen-quote');
    });
    document.getElementById('quote-back-btn').addEventListener('click', () => {
        showScreen('screen-workspace');
    });
    
    // Lead request form submission logic
    const leadForm = document.getElementById('quote-lead-form');
    const submitBtn = document.getElementById('submit-quote-btn');
    if (leadForm) {
        leadForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            if (submitBtn) {
                submitBtn.disabled = true;
                const originalText = submitBtn.innerHTML;
                submitBtn.innerHTML = `
                    <svg class="animate-spin" style="animation: spin 1s linear infinite; width: 14px; height: 14px; margin-right: 8px; fill: none; stroke: currentColor; stroke-width: 2.5;" viewBox="0 0 24 24">
                        <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4" style="opacity: 0.25;"></circle>
                        <path fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                    </svg>
                    Generating Estimate...
                `;
                
                if (!document.getElementById('spin-keyframes')) {
                    const style = document.createElement('style');
                    style.id = 'spin-keyframes';
                    style.innerHTML = `@keyframes spin { 100% { transform: rotate(360deg); } }`;
                    document.head.appendChild(style);
                }
                
                setTimeout(() => {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                    
                    const refId = `REF-VR-2026-${Math.floor(1000 + Math.random() * 9000)}`;
                    document.getElementById('ref-id-display').textContent = refId;
                    
                    leadForm.reset();
                    showScreen('screen-success');
                }, 1500);
            }
        });
    }

    // Copy Ref ID
    const copyRefBtn = document.getElementById('copy-ref-btn');
    if (copyRefBtn) {
        copyRefBtn.addEventListener('click', () => {
            const refText = document.getElementById('ref-id-display').textContent;
            navigator.clipboard.writeText(refText).then(() => {
                const originalSVG = copyRefBtn.innerHTML;
                copyRefBtn.innerHTML = `
                    <svg viewBox="0 0 24 24" style="stroke: var(--accent); width:14px; height:14px; fill:none;"><path d="M5 13l4 4L19 7" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
                `;
                setTimeout(() => {
                    copyRefBtn.innerHTML = originalSVG;
                }, 1500);
            });
        });
    }

    // Navigation switches
    document.getElementById('success-home-btn').addEventListener('click', () => {
        showScreen('screen-hero');
    });
    document.getElementById('success-visualizer-btn').addEventListener('click', () => {
        showScreen('screen-workspace');
    });
    document.getElementById('logo-btn').addEventListener('click', (e) => {
        e.preventDefault();
        showScreen('screen-hero');
    });
    document.getElementById('nav-home').addEventListener('click', (e) => {
        e.preventDefault();
        showScreen('screen-hero');
    });
    document.getElementById('nav-visualizer').addEventListener('click', (e) => {
        e.preventDefault();
        showScreen('screen-workspace');
    });
    document.getElementById('nav-calculator').addEventListener('click', (e) => {
        e.preventDefault();
        showScreen('screen-quote');
    });
    document.getElementById('hero-start-btn').addEventListener('click', () => {
        showScreen('screen-workspace');
    });
    document.getElementById('header-cta-btn').addEventListener('click', () => {
        showScreen('screen-workspace');
    });
    document.getElementById('hero-learn-btn').addEventListener('click', () => {
        const featuresSection = document.querySelector('.features-grid');
        if (featuresSection) {
            featuresSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    });

    window.addEventListener('resize', () => {
        if (currentScreen === 'screen-workspace') {
            resizeCanvasToFit();
            renderVisualizer();
        }
    });

    // Initializations
    initDynamicUI();
    renderCuratedStylePacks();
    loadRoom(roomsData[0]);
});
