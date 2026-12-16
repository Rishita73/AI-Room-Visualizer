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

    // Canvas & Contexts
    const canvas = document.getElementById('visualizer-canvas');
    const ctx = canvas.getContext('2d');
    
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
    const imageCache = { roomImage: new Image() };
    
    // Layout settings every room starts with, kept separately for the floor and the walls
    const LAYOUT_DEFAULTS = {
        scale: 0.18, rotation: 0, brightness: 1.0, shadowStrength: 0.55,
        pattern: 'grid', groutWidth: 0, groutColor: '#ffffff', finish: 'matte', slab: 0,
    };
    function layoutDefaults() {
        const settings = {};
        Object.entries(LAYOUT_DEFAULTS).forEach(([key, value]) => {
            settings[key] = value;
            settings[`wall${key[0].toUpperCase()}${key.slice(1)}`] = value;
        });
        return settings;
    }

    // Tiling Engine parameters & state
    let visualizerState = {
        target: 'floor', // the surface being edited: 'floor' or 'wall'

        // Layout settings (scale, pattern, wallScale, wallPattern...) are added from LAYOUT_DEFAULTS
        ...layoutDefaults(),
        polygon: [],

        mode: 'design', // 'design' or 'compare'

        // Server-rendered composited image (Option B)
        serverRenderedImage: null,
        
        // Room measurements (from /api/segment); null until this room is measured
        roomMetrics: null,
        roomStatus: 'measuring', // 'measuring', 'ready' or 'failed'

        // Camera, scale and walls behind those measurements; sent back so tiles are drawn at real size
        roomGeometry: null,

        // Sizes the customer typed in (feet); null means use the estimate from the photo
        customerSize: { width: null, length: null, height: null },
    };

    // Parse "… | 600 x 900 mm" -> {w:600, h:900}; falls back to 600x600.
    function parseTileMM(specs) {
        const m = (specs || '').match(/(\d{2,4})\s*[x×]\s*(\d{2,4})\s*mm/i);
        if (m) return { w: parseFloat(m[1]), h: parseFloat(m[2]) };
        return { w: 600, h: 600 };
    }
    
    // What each catalogue photo shows, so one tile can be cut out of it at its true size.
    // crop:    the part of the photo that is tile, as fractions (left, top, right, bottom),
    //          leaving out printed names and reflections
    // tiles:   how many tiles that part shows (across, down); one if left out
    // checker: those tiles alternate like a chessboard
    // fixed:   the tile has a pattern that must line up, so it is never turned or flipped
    // uneven:  the photo is brighter on one side
    const WHOLE_PHOTO = { crop: [0, 0, 1, 1] };
    const TILE_PHOTO_GUIDES = {
        'tile_1.png': WHOLE_PHOTO, 'tile_2.png': WHOLE_PHOTO, 'tile_3.png': WHOLE_PHOTO, 'tile_4.png': WHOLE_PHOTO,
        'tile_5.png': WHOLE_PHOTO, 'tile_6.png': WHOLE_PHOTO, 'tile_7.png': WHOLE_PHOTO,
        'WhatsApp Image 2026-07-23 at 17.59.28 (1).jpeg': { crop: [0.502, 0.5, 0.995, 0.992], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.29 (6).jpeg': { crop: [0.503, 0.503, 0.997, 0.993], fixed: true, uneven: true },
        'WhatsApp Image 2026-07-23 at 17.59.29 (7).jpeg': { crop: [0.493, 0.5, 0.985, 0.995], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.29 (8).jpeg': { crop: [0.505, 0.505, 0.995, 0.995], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.30 (6).jpeg': { crop: [0.507, 0.505, 0.995, 0.995], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.30 (7).jpeg': { crop: [0.508, 0.496, 0.997, 0.997], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.30 (8).jpeg': { crop: [0.505, 0.005, 0.995, 0.995], tiles: [1, 2], checker: true },
        'WhatsApp Image 2026-07-23 at 17.59.31 (5).jpeg': { crop: [0.5, 0.0, 0.995, 0.995], tiles: [1, 2], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.31 (6).jpeg': { crop: [0.495, 0.505, 0.985, 0.985], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.31 (7).jpeg': { crop: [0.507, 0.005, 0.995, 0.99], tiles: [1, 2], checker: true },
        'WhatsApp Image 2026-07-23 at 17.59.31 (8).jpeg': { crop: [0.5, 0.505, 0.998, 0.997], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.32 (3).jpeg': { crop: [0.505, 0.003, 0.993, 0.99], tiles: [1, 2], checker: true, fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.32 (4).jpeg': { crop: [0.507, 0.005, 0.995, 0.995], tiles: [1, 2], checker: true },
        'WhatsApp Image 2026-07-23 at 17.59.32 (5).jpeg': { crop: [0.505, 0.005, 0.985, 0.985], tiles: [1, 2], checker: true },
        'WhatsApp Image 2026-07-23 at 17.59.33 (4).jpeg': { crop: [0.5, 0.495, 0.995, 0.995], fixed: true },
        'WhatsApp Image 2026-07-23 at 17.59.33 (5).jpeg': { crop: [0.01, 0.52, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.33 (6).jpeg': { crop: [0.01, 0.53, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.33 (7).jpeg': { crop: [0.01, 0.52, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.34 (3).jpeg': { crop: [0.01, 0.51, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.34 (4).jpeg': { crop: [0.01, 0.51, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.34 (5).jpeg': { crop: [0.01, 0.51, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.35 (3).jpeg': { crop: [0.01, 0.515, 0.98, 0.985] },
        'WhatsApp Image 2026-07-23 at 17.59.35 (4).jpeg': { crop: [0.035, 0.235, 0.97, 0.925] },
        'WhatsApp Image 2026-07-23 at 17.59.35 (5).jpeg': { crop: [0.035, 0.125, 0.97, 0.905] },
        'WhatsApp Image 2026-07-23 at 17.59.36 (2).jpeg': { crop: [0.035, 0.19, 0.97, 0.915] },
    };

    // Adds a tile's real size, and how to cut it out of its photo, to a visualize request
    function appendTileDetails(fd, surface, tile) {
        const mm = parseTileMM(tile.specs);
        fd.append(`${surface}_tile_wmm`, mm.w);
        fd.append(`${surface}_tile_hmm`, mm.h);
        const guide = TILE_PHOTO_GUIDES[(tile.img || '').split('/').pop()];
        if (guide) fd.append(`${surface}_tile_guide`, JSON.stringify(guide));
    }

    // Debounce timer for server calls
    let visualizeDebounceTimer = null;
    
    // Blob URLs for cached room & tile files (for API calls)
    let cachedRoomBlob = null;
    let cachedFloorMaskBlob = null;
    let cachedFloorFgBlob = null;
    let cachedWallMaskBlob = null;

    // Numbers behind the quote on screen, kept as numbers so leads never re-read them from text
    let currentEstimate = { netSqft: 0, boxes: 0, adhesiveBags: 0, total: 0 };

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
            img: "assets/materials/drive_sync/WhatsApp Image 2026-07-23 at 17.59.28 (1).jpeg",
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

    // Default setups
    activeRoom = roomsData[0];
    let activeFloorTile = materialsData[0];
    let activeWallTile = null;
    const tileOn = (surface) => surface === 'wall' ? activeWallTile : activeFloorTile;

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
        } else if (screenId === 'screen-dashboard') {
            document.getElementById('nav-visualizer').classList.add('active');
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
        // Room cards can be reached with Tab and chosen with Enter or Space
        function actLikeButton(card) {
            card.tabIndex = 0;
            card.setAttribute('role', 'button');
            card.addEventListener('keydown', (e) => {
                if (e.key !== 'Enter' && e.key !== ' ') return;
                e.preventDefault();
                card.click();
            });
        }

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
                actLikeButton(card);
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
                actLikeButton(card);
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

        // Material Catalog Filtering chips (the Rooms tab has its own set of chips)
        document.querySelectorAll('.filter-chip[data-filter]').forEach(chip => {
            chip.addEventListener('click', () => {
                document.querySelectorAll('.filter-chip[data-filter]').forEach(c => c.classList.remove('active'));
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
            card.className = `product-card ${mat.id === tileOn(visualizerState.target)?.id ? 'active' : ''}`;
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
    // Every room load gets a number. Replies that belong to an older load are dropped,
    // so a slow answer can't overwrite the room now on screen.
    let roomLoadSeq = 0;

    function loadImage(src) {
        return new Promise((resolve, reject) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => reject(new Error(`Could not load image: ${String(src).slice(0, 80)}`));
            img.src = src;
        });
    }

    // Turns a customer's photo upright and shrinks it to the size the AI works at, so a
    // phone doesn't re-send a multi-megabyte original with every tile change.
    const MAX_ROOM_PHOTO_PX = 1280;
    async function prepareRoomPhoto(file) {
        const url = URL.createObjectURL(file);
        try {
            const photo = await loadImage(url); // the browser applies the rotation tag here
            const scale = Math.min(1, MAX_ROOM_PHOTO_PX / Math.max(photo.naturalWidth, photo.naturalHeight));
            const tmp = document.createElement('canvas');
            tmp.width = Math.max(1, Math.round(photo.naturalWidth * scale));
            tmp.height = Math.max(1, Math.round(photo.naturalHeight * scale));
            const tmpCtx = tmp.getContext('2d');
            tmpCtx.fillStyle = '#ffffff'; // transparent PNGs would otherwise turn black
            tmpCtx.fillRect(0, 0, tmp.width, tmp.height);
            tmpCtx.imageSmoothingQuality = 'high';
            tmpCtx.drawImage(photo, 0, 0, tmp.width, tmp.height);
            const blob = await new Promise(resolve => tmp.toBlob(resolve, 'image/jpeg', 0.92));
            if (!blob) throw new Error('Could not prepare the photo');
            return blob;
        } finally {
            URL.revokeObjectURL(url);
        }
    }

    // ---- Talking to the server ----

    function pause(ms, signal) {
        return new Promise((resolve, reject) => {
            const timer = setTimeout(resolve, ms);
            signal?.addEventListener('abort', () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
        });
    }

    // Sends a request and returns the reply. When the server is full it waits and tries again.
    // Errors carry `status` and, when the server explained the problem, a `message` fit to show.
    async function callServer(url, options = {}, onBusy = null) {
        for (let attempt = 1; ; attempt++) {
            const res = await fetch(url, options);
            if (res.ok) return res.json();
            if (res.status === 503 && attempt < 10) {
                if (onBusy) onBusy();
                const seconds = Math.min(15, Number(res.headers.get('Retry-After')) || 5);
                await pause(seconds * 1000 * (0.8 + Math.random() * 0.5), options.signal);
                continue;
            }
            const reply = await res.json().catch(() => ({}));
            const error = new Error(typeof reply.detail === 'string' ? reply.detail : '');
            error.status = res.status;
            throw error;
        }
    }

    // True when the server turned down what was sent, so sending it again won't help
    const wasRefused = (error) => error.status >= 400 && error.status < 500;

    // The server's own explanation when there is one
    const explain = (error, otherwise) => (error.status && error.message) || otherwise;

    // A message under the photo, with a "Try again" button when there is something to retry
    const noticeBox = document.getElementById('workspace-notice');
    const noticeRetry = document.getElementById('workspace-notice-retry');
    let noticeAction = null;
    function showNotice(text, retry = null) {
        document.getElementById('workspace-notice-text').textContent = text;
        noticeAction = retry;
        noticeRetry.hidden = !retry;
        noticeBox.hidden = false;
    }
    function hideNotice() {
        noticeBox.hidden = true;
    }
    noticeRetry.addEventListener('click', () => {
        hideNotice();
        if (noticeAction) noticeAction();
    });

    // Requests in progress, cancelled as soon as their answer is no longer wanted
    let roomRequest = null;
    let tilesRequest = null;

    function cancelVisualization() {
        clearTimeout(visualizeDebounceTimer);
        currentVisualizeSeq++;
        tilesRequest?.abort();
        showCanvasShimmer(false);
    }

    // Forget everything detected, measured or rendered for the previous room
    function clearRoomAnalysis() {
        cancelVisualization();
        roomRequest?.abort();
        hideNotice();

        cachedRoomBlob = null;
        cachedFloorMaskBlob = null;
        cachedFloorFgBlob = null;
        cachedWallMaskBlob = null;

        visualizerState.serverRenderedImage = null;
        visualizerState.polygon = [];
        visualizerState.roomMetrics = null;
        visualizerState.roomStatus = 'measuring';
        visualizerState.roomGeometry = null;
        visualizerState.customerSize = { width: null, length: null, height: null };
        wastageChoice = null;

        if (outlineSvg) outlineSvg.innerHTML = '';
        updateBOQCalculator();
    }

    // Loads a preset room, or the customer's own photo when `uploadedFile` is given
    async function loadRoom(room, uploadedFile = null) {
        const seq = ++roomLoadSeq;
        const isStale = () => seq !== roomLoadSeq;

        activeRoom = room;
        document.getElementById('workspace-room-name').textContent = room.name;
        document.getElementById('workspace-room-sub').textContent = room.sub;
        
        // Synced presets state selection highlight inside Workspace Tab
        document.querySelectorAll('#rooms-list .room-card').forEach(c => {
            if (c.dataset.id === room.id) c.classList.add('active');
            else c.classList.remove('active');
        });

        clearRoomAnalysis();
        view.level = 0;

        // Show Loading Overlay
        const loading = document.getElementById('workspace-loading');
        const loadingText = document.getElementById('loading-text');
        if (loadingText) loadingText.textContent = uploadedFile ? 'Analyzing Custom Room...' : 'Analyzing Room Layout...';
        if (loading) loading.style.display = 'flex';
        const loadingNote = document.getElementById('loading-note');
        loadingNote.textContent = 'AI is detecting floor & wall boundaries';
        const slowTimer = setTimeout(() => {
            if (!isStale()) loadingNote.textContent = 'Still working. This is taking a little longer than usual.';
        }, 15000);
        roomRequest = new AbortController();
        const { signal } = roomRequest;

        let roomImage = null;
        let roomBlob = null;
        try {
            if (uploadedFile) {
                roomBlob = await prepareRoomPhoto(uploadedFile);
                room.img = room.cardImg = URL.createObjectURL(roomBlob);
            }
            roomImage = await loadImage(room.img);
            if (isStale()) return;
            imageCache.roomImage = roomImage;
            resizeCanvasToFit();
            renderVisualizer();
            
            if (!roomBlob) roomBlob = await (await fetch(room.img)).blob();
            if (isStale()) return;
            
            const formData = new FormData();
            formData.append('file', roomBlob, 'room.jpg');
            
            const data = await callServer('/api/segment', { method: 'POST', body: formData, signal }, () => {
                if (isStale()) return;
                clearTimeout(slowTimer);
                loadingNote.textContent = 'Lots of people are designing right now. Your photo is in the queue.';
            });
            if (isStale()) return;
            
            // Cache blobs for /api/visualize calls
            cachedRoomBlob = roomBlob;
            cachedFloorMaskBlob = data.floor_mask ? dataUrlToBlob(data.floor_mask) : null;
            cachedFloorFgBlob = data.floor_fg_mask ? dataUrlToBlob(data.floor_fg_mask) : null;
            cachedWallMaskBlob = data.wall_mask ? dataUrlToBlob(data.wall_mask) : null;
            
            const hasMetrics = !!(data.room_metrics && data.room_metrics.floor_area_sqft);
            visualizerState.polygon = data.floor_polygon || [];
            visualizerState.roomMetrics = hasMetrics ? data.room_metrics : null;
            visualizerState.roomStatus = hasMetrics ? 'ready' : 'failed';
            visualizerState.roomGeometry = data.room_geometry || null;

            // Update 60-30-10 palette and contractor BOQ / quote
            if (data.palette) {
                visualizerState.palette = data.palette;
                updatePaletteUI(data.palette);
            }
            updateBOQCalculator();

            // Render outline for active floor
            drawOutlineSVG(data.floor_polygon, data.width, data.height);
            
            if (activeFloorTile || activeWallTile) {
                requestServerVisualization();
            } else {
                renderVisualizer();
            }
            
        } catch (err) {
            if (isStale()) return;
            console.error('Error loading room or segmentation:', err);
            // Never leave the previous room's photo under the new room's name
            if (!roomImage) imageCache.roomImage = new Image();
            cachedRoomBlob = roomBlob;
            visualizerState.roomStatus = 'failed';
            updateBOQCalculator();
            renderVisualizer();
            if (uploadedFile && !roomImage) {
                alert("This photo couldn't be opened. Please try a JPG or PNG photo.");
            } else {
                showNotice(explain(err, "We couldn't analyse this room. Please check your connection."),
                    wasRefused(err) ? null : () => loadRoom(room, uploadedFile));
            }
        } finally {
            clearTimeout(slowTimer);
            if (!isStale() && loading) loading.style.display = 'none';
        }
    }

    function selectTile(mat) {
        if (visualizerState.target === 'wall') activeWallTile = mat;
        else activeFloorTile = mat;

        refreshSelectionUI();
        requestServerVisualization();
    }

    // Applies a matching floor and wall tile together (style packs, palette suggestions)
    function applyTilePair(floorMat, wallMat, floorFinish, wallFinish) {
        activeFloorTile = floorMat;
        activeWallTile = wallMat;
        visualizerState.finish = floorFinish;
        visualizerState.wallFinish = wallFinish;

        updateFinishButtonsUI(visualizerState.target === 'wall' ? wallFinish : floorFinish);

        showPanelTab('tab-materials'); // shows the active selection
        refreshSelectionUI();
        requestServerVisualization();
    }

    // Shows the selected tile in the footer, catalogue and estimates
    function refreshSelectionUI() {
        boxChoice = null; // a newly picked tile comes in its own box
        if (scaleVal) scaleVal.textContent = shownTileSize(visualizerState.target);
        showSelectedTile();
        updateBOQCalculator();
    }

    // The footer card and the highlighted catalogue card, for the surface being edited
    function showSelectedTile() {
        const tile = tileOn(visualizerState.target);
        document.getElementById('selected-material-img').src = tile ? tile.img : 'assets/placeholder.png';
        setText('selected-material-brand', tile ? tile.brand : (visualizerState.target === 'wall' ? 'Walls' : 'Floor'));
        setText('selected-material-name', tile ? tile.name : 'No tile applied');
        setText('selected-material-price', tile ? `₹${tile.price} / sq.ft` : 'Shown as in your photo');
        document.querySelectorAll('.product-card').forEach(c => {
            c.classList.toggle('active', c.dataset.id === tile?.id);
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

    // Loaded tile images by URL. Failed loads are forgotten so they can be retried.
    const tileImages = new Map();
    function loadTileImage(tile) {
        if (!tileImages.has(tile.img)) {
            const pending = loadImage(tile.img);
            pending.catch(() => tileImages.delete(tile.img));
            tileImages.set(tile.img, pending);
        }
        return tileImages.get(tile.img);
    }
    
    // The tile's own photo file, fetched once. Re-encoding it from the page can take seconds.
    const tileFiles = new Map();
    async function loadTileFile(tile, image) {
        if (!tileFiles.has(tile.img)) {
            let file = null;
            try {
                const res = await fetch(tile.img);
                if (res.ok) file = await res.blob();
            } catch (e) { /* fall through to the copy on the page */ }
            if (!file || !file.size) file = await imageToBlob(image);
            if (!file) return null;
            tileFiles.set(tile.img, file);
        }
        return tileFiles.get(tile.img);
    }

    // Core function: POST room + floor_tile + wall_tile + params to /api/visualize
    async function requestServerVisualization() {
        tilesRequest?.abort();
        const seq = ++currentVisualizeSeq;
        hideNotice();
        if (!cachedRoomBlob) {
            console.warn('[Visualize] No cached room blob yet.');
            renderVisualizer();
            return;
        }
        
        const floorTile = activeFloorTile;
        const wallTile = activeWallTile;
        if (!floorTile && !wallTile) {
            visualizerState.serverRenderedImage = null;
            renderVisualizer();
            return;
        }
        
        showCanvasShimmer(true);
        
        try {
            // Wait for the images of the tiles that are selected right now, so a render
            // can never go out with a blank or previously selected tile.
            const [floorTileImage, wallTileImage] = await Promise.all([
                floorTile ? loadTileImage(floorTile) : null,
                wallTile ? loadTileImage(wallTile) : null,
            ]);
            if (seq !== currentVisualizeSeq) return;

            const fd = new FormData();
            fd.append('room', cachedRoomBlob, 'room.jpg');
            
            if (floorTile) {
                const floorTileBlob = await loadTileFile(floorTile, floorTileImage);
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
                    appendTileDetails(fd, 'floor', floorTile);
                    fd.append('floor_slab',            visualizerState.slab ? 1 : 0);
                }
            }

            if (wallTile && cachedWallMaskBlob) {
                const wallTileBlob = await loadTileFile(wallTile, wallTileImage);
                if (wallTileBlob) {
                    fd.append('wall_tile', wallTileBlob, 'wall_tile.jpg');
                    fd.append('wall_scale', visualizerState.wallScale);
                    fd.append('wall_rotation', visualizerState.wallRotation);
                    fd.append('wall_brightness', visualizerState.wallBrightness);
                    fd.append('wall_finish', visualizerState.wallFinish);
                    fd.append('wall_pattern', visualizerState.wallPattern);
                    fd.append('wall_grout_width', visualizerState.wallGroutWidth);
                    fd.append('wall_grout_color', visualizerState.wallGroutColor);
                    fd.append('wall_shadow_strength', visualizerState.wallShadowStrength);
                    fd.append('wall_slab', visualizerState.wallSlab ? 1 : 0);
                    appendTileDetails(fd, 'wall', wallTile);
                }
            }
            
            // Encoding the tiles takes a moment; stop if the room or tile changed meanwhile
            if (seq !== currentVisualizeSeq) return;

            if (cachedFloorMaskBlob) fd.append('floor_mask', cachedFloorMaskBlob, 'floor_mask.png');
            if (cachedFloorFgBlob)   fd.append('floor_fg_mask', cachedFloorFgBlob, 'floor_fg.png');
            if (cachedWallMaskBlob)  fd.append('wall_mask', cachedWallMaskBlob, 'wall_mask.png');
            const geometry = correctedRoomGeometry();
            if (geometry) fd.append('room_geometry', JSON.stringify(geometry));
            
            tilesRequest = new AbortController();
            const data = await callServer('/api/visualize', { method: 'POST', body: fd, signal: tilesRequest.signal });
            
            // If another request or reset happened while waiting, ignore this response
            if (seq !== currentVisualizeSeq || (!activeFloorTile && !activeWallTile)) {
                return;
            }

            // Cache and display
            visualizerState.serverRenderedImage = data.image;
            renderVisualizer();
            
        } catch (err) {
            if (seq !== currentVisualizeSeq) return; // cancelled: a newer choice is on its way
            console.error('[Visualize] Server render failed:', err);
            visualizerState.serverRenderedImage = null;
            renderVisualizer();
            showNotice(explain(err, "The tiles couldn't be drawn. Please check your connection."),
                wasRefused(err) ? null : requestServerVisualization);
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
        updateCostCalculator();
    }

    // Helper: canvas Image element → Blob (Lossless high-resolution PNG)
    function imageToBlob(imgEl) {
        return new Promise((resolve) => {
            // An image that hasn't loaded would become a blank tile, which renders black
            if (!imgEl || !imgEl.naturalWidth) return resolve(null);
            try {
                const tmp = document.createElement('canvas');
                tmp.width  = imgEl.naturalWidth;
                tmp.height = imgEl.naturalHeight;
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

    // Below this width the workspace stacks and the photo stays pinned above the tiles (see style.css)
    const stackedLayout = window.matchMedia('(max-width: 968px)');

    function maxPhotoHeight(availableWidth) {
        const screenHeight = document.documentElement.clientHeight;
        if (stackedLayout.matches && screenHeight <= 500) return screenHeight * 0.8; // phone held sideways
        if (stackedLayout.matches) return screenHeight * 0.45; // leaves room for the tiles below
        return availableWidth * 0.75;
    }

    // Sizes the picture frame to the photo's own shape, so nothing is stretched or cropped
    function resizeCanvasToFit() {
        const stage = document.getElementById('canvas-stage');
        const frame = stage.querySelector('.canvas-outer-container');
        const stageStyle = getComputedStyle(stage);
        const visibleWidth = stage.clientWidth - parseFloat(stageStyle.paddingLeft) - parseFloat(stageStyle.paddingRight);
        // On other screens the stage is hidden; still draw at a usable size for the PDF quote
        const isVisible = visibleWidth > 0;
        const available = isVisible ? visibleWidth : 960;

        const photo = imageCache.roomImage;
        const ratio = photo.naturalWidth ? photo.naturalWidth / photo.naturalHeight : 4 / 3;
        const width = Math.round(Math.min(available, maxPhotoHeight(available) * ratio));
        const height = Math.round(width / ratio);
        // At least as detailed as the photo itself, for zooming in and for the saved image
        const detail = Math.max(Math.min(window.devicePixelRatio || 1, 2), (imageCache.roomImage.naturalWidth || 0) / width);

        [canvas, compareCanvasBefore, compareCanvasAfter].forEach(c => {
            c.width = Math.round(width * detail);
            c.height = Math.round(height * detail);
            c.style.width = `${width}px`;
            c.style.height = `${height}px`;
        });

        if (isVisible) {
            frame.style.width = `${width}px`;
            frame.style.height = `${height}px`;
            // Lets the panel tabs pin themselves right below the photo
            document.getElementById('workspace-container').style.setProperty('--photo-height', `${stage.offsetHeight}px`);
            applyZoom();
        }
    }

    // --- Zoom buttons: a closer look at the photo, which can then be dragged around ---
    const ZOOM_LEVELS = [1, 1.5, 2, 3];
    const photoFrame = document.querySelector('.canvas-outer-container');
    const designLayer = document.getElementById('canvas-container-design');
    const zoomInBtn = document.getElementById('toolbar-zoom-in');
    const zoomOutBtn = document.getElementById('toolbar-zoom-out');
    const view = { level: 0, x: 0, y: 0 };

    function applyZoom() {
        const zoom = ZOOM_LEVELS[view.level];
        // Never show anything past the edge of the photo
        const clamp = (offset, size) => Math.max(-size * (zoom - 1) / 2, Math.min(size * (zoom - 1) / 2, offset));
        view.x = clamp(view.x, photoFrame.clientWidth);
        view.y = clamp(view.y, photoFrame.clientHeight);
        photoFrame.style.setProperty('--zoom', zoom);
        photoFrame.classList.toggle('zoomed', zoom > 1);
        const transform = zoom > 1 ? `translate(${view.x}px, ${view.y}px) scale(${zoom})` : '';
        [designLayer, document.querySelector('.split-slider-wrapper')].forEach(layer => { layer.style.transform = transform; });
        zoomInBtn.disabled = view.level === ZOOM_LEVELS.length - 1;
        zoomOutBtn.disabled = view.level === 0;
    }

    function changeZoom(step) {
        const before = ZOOM_LEVELS[view.level];
        view.level = Math.max(0, Math.min(ZOOM_LEVELS.length - 1, view.level + step));
        // Keep the same spot in the middle
        const ratio = ZOOM_LEVELS[view.level] / before;
        view.x *= ratio;
        view.y *= ratio;
        applyZoom();
    }
    zoomInBtn.addEventListener('click', () => changeZoom(1));
    zoomOutBtn.addEventListener('click', () => changeZoom(-1));

    let dragFrom = null;
    designLayer.addEventListener('pointerdown', (e) => {
        if (view.level === 0 || e.button !== 0 || e.target.closest('.canvas-hotspot')) return;
        dragFrom = { x: e.clientX - view.x, y: e.clientY - view.y };
        designLayer.setPointerCapture(e.pointerId);
    });
    designLayer.addEventListener('pointermove', (e) => {
        if (!dragFrom) return;
        view.x = e.clientX - dragFrom.x;
        view.y = e.clientY - dragFrom.y;
        applyZoom();
    });
    ['pointerup', 'pointercancel'].forEach(type => designLayer.addEventListener(type, () => { dragFrom = null; }));

    // Core workspace compositor — draws photorealistic server-rendered image
    function renderVisualizer() {
        const W = canvas.width;
        const H = canvas.height;
        if (!W || !H || !imageCache.roomImage || !imageCache.roomImage.complete) return;
        
        ctx.clearRect(0, 0, W, H);
        ctx.drawImage(imageCache.roomImage, 0, 0, W, H);
        
        // If we have a server-rendered composite image, draw that on top
        if (visualizerState.serverRenderedImage) {
            const renderedSrc = visualizerState.serverRenderedImage;
            const serverImg = new Image();
            serverImg.onload = () => {
                // The room or tile may have changed while this image was decoding
                if (renderedSrc !== visualizerState.serverRenderedImage) return;
                ctx.clearRect(0, 0, W, H);
                ctx.drawImage(serverImg, 0, 0, W, H);
                if (visualizerState.mode === 'compare') {
                    updateCompareCanvases();
                }
            };
            serverImg.src = renderedSrc;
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
            setComparePosition(50);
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

    function setComparePosition(percentage) {
        compareAfterWrapper.style.width = `${percentage}%`;
        splitSliderBar.style.left = `${percentage}%`;
        splitSliderBar.setAttribute('aria-valuenow', Math.round(percentage));
    }
    splitSliderBar.addEventListener('keydown', (e) => {
        const step = { ArrowLeft: -5, ArrowRight: 5 }[e.key];
        if (!step) return;
        e.preventDefault();
        setComparePosition(Math.max(0, Math.min(100, Number(splitSliderBar.getAttribute('aria-valuenow')) + step)));
    });

    const compareSlider = document.querySelector('.split-slider-wrapper');
    let isComparing = false;

    function dragCompareSlider(e) {
        const rect = compareSlider.getBoundingClientRect();
        setComparePosition(Math.max(0, Math.min(100, (e.clientX - rect.left) / rect.width * 100)));
    }

    // Pointer events cover mouse, touch and pen. CSS `touch-action: pan-y` keeps vertical
    // swipes scrolling the page while sideways drags move the slider.
    compareSlider.addEventListener('pointerdown', (e) => {
        if (e.button !== 0) return;
        isComparing = true;
        compareSlider.setPointerCapture(e.pointerId);
        dragCompareSlider(e);
    });
    compareSlider.addEventListener('pointermove', (e) => {
        if (isComparing) dragCompareSlider(e);
    });
    ['pointerup', 'pointercancel'].forEach(type => {
        compareSlider.addEventListener(type, () => { isComparing = false; });
    });

    // --- Saving the design ---

    function downloadFile(blob, extension) {
        const names = [activeRoom.name, activeFloorTile?.name, activeWallTile?.name].filter(Boolean);
        const link = document.createElement('a');
        link.download = `VisionRoom ${names.join(' ')}`.replace(/[^a-z0-9]+/gi, '-') + `.${extension}`;
        link.href = URL.createObjectURL(blob);
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    }
    const canvasToJpeg = (source, quality) => new Promise(resolve => source.toBlob(resolve, 'image/jpeg', quality));

    // 1. The picture on its own
    document.getElementById('toolbar-screenshot').addEventListener('click', async () => {
        downloadFile(await canvasToJpeg(canvas, 0.95), 'jpg');
    });

    // 2. A one-page PDF: the picture, the tiles used and the estimate
    document.getElementById('toolbar-export-catalog').addEventListener('click', async () => {
        downloadFile(await pageToPdf(await drawDesignSheet()), 'pdf');
    });

    // Draws a tile's photo as a square, without the packaging or captions some photos include
    function drawSwatch(pCtx, image, tile, x, y, size) {
        const [x0, y0, x1, y1] = TILE_PHOTO_GUIDES[(tile.img || '').split('/').pop()]?.crop || [0, 0, 1, 1];
        const w = (x1 - x0) * image.naturalWidth;
        const h = (y1 - y0) * image.naturalHeight;
        const side = Math.min(w, h);
        pCtx.drawImage(image, x0 * image.naturalWidth + (w - side) / 2, y0 * image.naturalHeight + (h - side) / 2, side, side, x, y, size, size);
        pCtx.strokeStyle = '#cbd5e1';
        pCtx.strokeRect(x, y, size, size);
    }

    async function drawDesignSheet() {
        const page = document.createElement('canvas'); // A4 shape
        page.width = 1240;
        page.height = 1754;
        const pCtx = page.getContext('2d');
        const left = 80;
        const width = page.width - 2 * left;
        const write = (text, x, y, font, color, maxWidth) => {
            pCtx.font = `${font} "Plus Jakarta Sans", sans-serif`;
            pCtx.fillStyle = color;
            pCtx.fillText(text, x, y, maxWidth);
        };
        const box = (y, height) => {
            pCtx.fillStyle = '#f8fafc';
            pCtx.fillRect(left, y, width, height);
            pCtx.strokeStyle = '#cbd5e1';
            pCtx.lineWidth = 2;
            pCtx.strokeRect(left, y, width, height);
        };

        pCtx.fillStyle = '#ffffff';
        pCtx.fillRect(0, 0, page.width, page.height);
        write('VISIONROOM AI', left, 100, 'bold 36px', '#0f172a');
        write(`Design sheet · ${activeRoom.name}`, left, 134, '600 18px', '#64748b', 800);
        write(new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }), left + width - 120, 134, '600 18px', '#64748b', 120);

        // The picture as it is on screen
        const frameH = 780;
        const fit = Math.min(width / canvas.width, frameH / canvas.height);
        pCtx.drawImage(canvas, left + (width - canvas.width * fit) / 2, 170, canvas.width * fit, canvas.height * fit);
        let y = 170 + canvas.height * fit + 30;

        // One card for each surface with a new tile
        const surfaces = ['floor', 'wall'].filter(tileOn);
        for (const surface of surfaces) {
            const tile = tileOn(surface);
            const setting = (name) => visualizerState[surface === 'wall' ? `wall${name[0].toUpperCase()}${name.slice(1)}` : name];
            box(y, 210);
            drawSwatch(pCtx, await loadTileImage(tile), tile, left + 25, y + 25, 160);
            write(surface === 'wall' ? 'WALL TILE' : 'FLOOR TILE', left + 215, y + 50, 'bold 15px', '#4f46e5');
            write(tile.name, left + 215, y + 85, 'bold 24px', '#0f172a', 400);
            write(tile.brand, left + 215, y + 115, '600 17px', '#334155', 400);
            write(tile.specs || '', left + 215, y + 143, '600 15px', '#64748b', 400);
            write(`₹${tile.price} / sq.ft`, left + 215, y + 180, 'bold 20px', '#059669', 400);
            [
                ['Layout', layoutName(surface)],
                ['Tile size', shownTileSize(surface)],
                ['Angle', `${setting('rotation')}°`],
                ['Grout', setting('groutWidth') ? `${setting('groutWidth')} mm` : 'None'],
                ['Finish', ({ matte: 'Matte', satin: 'Satin' })[setting('finish')] || 'Polished'],
            ].forEach(([label, value], i) => {
                write(label, left + 660, y + 45 + i * 34, '600 16px', '#64748b');
                write(value, left + 780, y + 45 + i * 34, 'bold 16px', '#0f172a', 280);
            });
            y += 230;
        }

        const estimate = calculateEstimate(tiledSurfaces());
        box(y, 110);
        if (!surfaces.length) {
            write('No tiles applied. This is the original room.', left + 25, y + 62, '600 18px', '#334155', width - 50);
        } else if (!estimate.room.measured) {
            write('Enter your room size in the app to get an estimate.', left + 25, y + 62, '600 18px', '#334155', width - 50);
        } else {
            const { size } = estimate.room;
            [
                ['Room size', `${size.width} × ${size.length} × ${size.height} ft`],
                ['Area to tile', `${estimate.netSqft} sq.ft`],
                ['Tiles', `${estimate.boxes} boxes`],
                ['Estimated total', rupees(estimate.total)],
            ].forEach(([label, value], i) => {
                write(label, left + 25 + i * 265, y + 45, '600 16px', '#64748b');
                write(value, left + 25 + i * 265, y + 80, 'bold 21px', '#0f172a', 250);
            });
            write(`Room size: ${roomSizeSource()}. Includes adhesive, grout, skirting, 18% GST and delivery.`, left, y + 142, '600 15px', '#64748b', width);
        }
        write('A guide for planning. Please measure your room before ordering.', left, page.height - 50, '600 15px', '#94a3b8', width);
        return page;
    }

    // Wraps a drawn page in a PDF file. A PDF is a numbered list of objects, then a table
    // saying how many bytes into the file each one starts.
    async function pageToPdf(page) {
        const picture = await canvasToJpeg(page, 0.93);
        const [w, h] = [595.28, 841.89]; // A4 in points
        const draw = `q ${w} 0 0 ${h} 0 0 cm /Pic Do Q`;
        const objects = [
            ['<< /Type /Catalog /Pages 2 0 R >>'],
            ['<< /Type /Pages /Kids [3 0 R] /Count 1 >>'],
            [`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${w} ${h}] /Resources << /XObject << /Pic 5 0 R >> >> /Contents 4 0 R >>`],
            [`<< /Length ${draw.length} >>\nstream\n${draw}\nendstream`],
            [`<< /Type /XObject /Subtype /Image /Width ${page.width} /Height ${page.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${picture.size} >>\nstream\n`, picture, '\nendstream'],
        ];
        const parts = ['%PDF-1.4\n'];
        let size = parts[0].length;
        const add = (part) => { parts.push(part); size += part.size ?? part.length; };
        const starts = objects.map((object, i) => {
            const start = size;
            [`${i + 1} 0 obj\n`, ...object, '\nendobj\n'].forEach(add);
            return start;
        });
        const table = size;
        add(`xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`);
        starts.forEach(start => add(`${String(start).padStart(10, '0')} 00000 n \n`));
        add(`trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${table}\n%%EOF`);
        return new Blob(parts, { type: 'application/pdf' });
    }

    // --- Control Sliders Listeners ---
    
    // Helper to synchronize sliders UI when switching between Floor and Wall modes
    function syncSlidersUI() {
        const isFloor = visualizerState.target === 'floor';
        const currentScale = isFloor ? visualizerState.scale : visualizerState.wallScale;
        const currentRotation = isFloor ? visualizerState.rotation : visualizerState.wallRotation;
        const currentBrightness = isFloor ? visualizerState.brightness : visualizerState.wallBrightness;
        const currentShadow = isFloor ? visualizerState.shadowStrength : visualizerState.wallShadowStrength;
        const currentGroutWidth = isFloor ? visualizerState.groutWidth : visualizerState.wallGroutWidth;
        const currentGroutColor = isFloor ? visualizerState.groutColor : visualizerState.wallGroutColor;
        const currentPattern = isFloor ? visualizerState.pattern : visualizerState.wallPattern;
        const currentFinish = isFloor ? visualizerState.finish : visualizerState.wallFinish;
        const currentSlab = isFloor ? visualizerState.slab : visualizerState.wallSlab;
        
        if (scaleSlider) {
            scaleSlider.value = currentScale;
            scaleVal.textContent = shownTileSize(visualizerState.target);
        }
        if (rotSlider) {
            rotSlider.value = currentRotation;
            rotVal.textContent = `${currentRotation}°`;
        }
        if (brightSlider) {
            const brightPct = Math.round(currentBrightness * 100);
            brightSlider.value = brightPct;
            brightVal.textContent = `${brightPct}%`;
        }
        if (shadowSlider) {
            const shadowPct = Math.round(currentShadow * 100);
            shadowSlider.value = shadowPct;
            shadowVal.textContent = `${shadowPct}%`;
        }
        if (groutWidthSlider) {
            groutWidthSlider.value = currentGroutWidth;
            groutWidthVal.textContent = currentGroutWidth === 0 ? 'None' : `${currentGroutWidth} mm`;
        }

        document.querySelectorAll('.grout-swatch').forEach(s => {
            if (s.dataset.color === currentGroutColor) s.classList.add('active');
            else s.classList.remove('active');
        });
        document.querySelectorAll('.pattern-btn').forEach(b => {
            if (b.dataset.pattern === currentPattern) b.classList.add('active');
            else b.classList.remove('active');
        });
        updateFinishButtonsUI(currentFinish);
        document.querySelectorAll('.slab-btn').forEach(b => {
            if (parseInt(b.dataset.slab, 10) === (currentSlab || 0)) b.classList.add('active');
            else b.classList.remove('active');
        });
        
        showSelectedTile();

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

    // The tile size being drawn: its real size, or what the size slider makes of it
    const REAL_SIZE = 0.18;
    function shownTileSize(surface) {
        const isWall = surface === 'wall';
        if (isWall ? visualizerState.wallSlab : visualizerState.slab) return 'Continuous slab';
        const { w, h } = parseTileMM(quoteTile(surface).specs);
        const times = (isWall ? visualizerState.wallScale : visualizerState.scale) / REAL_SIZE;
        if (Math.abs(times - 1) < 0.03) return `${w} × ${h} mm (real size)`;
        const mult = Math.min(3, Math.max(0.4, times));
        return `${Math.round(w * mult / 10) * 10} × ${Math.round(h * mult / 10) * 10} mm`;
    }

    // Tile size slider
    const scaleSlider = document.getElementById('adjust-scale');
    const scaleVal = document.getElementById('value-scale');
    if (scaleSlider && scaleVal) {
        scaleSlider.addEventListener('input', (e) => {
            const val = parseFloat(e.target.value);
            if (visualizerState.target === 'floor') {
                visualizerState.scale = val;
            } else {
                visualizerState.wallScale = val;
            }
            scaleVal.textContent = shownTileSize(visualizerState.target);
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
            groutWidthVal.textContent = val === 0 ? 'None' : `${val} mm`;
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
            wastageChoice = null; // some layouts need more cutting
            updateBOQCalculator();
            debouncedVisualize(150);
        });
    });

    // Surface finish buttons Matte / Satin / Polished (PBR)
    document.querySelectorAll('.finish-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const fin = btn.dataset.finish;
            updateFinishButtonsUI(fin);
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
            if (scaleVal) scaleVal.textContent = shownTileSize(visualizerState.target);
            wastageChoice = null;
            updateBOQCalculator();
            debouncedVisualize(150);
        });
    });

    // "↺ Default": every layout setting back to normal, keeping the chosen tiles
    function resetAllLayouts() {
        Object.assign(visualizerState, layoutDefaults());
        wastageChoice = null;
        syncSlidersUI();
        updateBOQCalculator();
        debouncedVisualize(120);
    }

    // "Reset": back to the original photo, with no tiles
    function resetToOriginalRoom() {
        cancelVisualization();
        hideNotice();
        activeFloorTile = null;
        activeWallTile = null;
        visualizerState.serverRenderedImage = null;
        Object.assign(visualizerState, layoutDefaults());
        boxChoice = null;
        wastageChoice = null;

        syncSlidersUI();
        updateBOQCalculator();
        updateCostEstimator();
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

                applyTilePair(fMat, wMat, fFinish, wFinish);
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

                applyTilePair(fMat, wMat, pack.floorFinish, pack.wallFinish);
            });
        });
    }

    function updateFinishButtonsUI(finishName) {
        if (finishName === 'polished') finishName = 'glossy'; // the "Polished" button's value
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
    const SQFT_PER_M2 = 10.7639;
    const FT_PER_M = 3.28084;
    const DOORWAY_FT = 3;             // skirting skips one doorway
    const TILES_PER_BOX = { '200x1200': 5, '300x600': 8, '600x600': 4, '600x1200': 2 };
    const CUT_HEAVY_LAYOUTS = ['diagonal', 'diagonal_brick', 'herringbone', 'chevron', 'basketweave', 'windmill'];

    // Buttons the customer pressed; null means follow the selected tile and layout,
    // and picking another tile (box) or layout or room (wastage) goes back to that
    let boxChoice = null;
    let wastageChoice = null;

    // ---- Room size: estimated from the photo, or typed in by the customer ----

    // A ceiling height or wall-to-wall width that the photo shows also tells us the scale of
    // everything else in it, so correcting one improves the rest.
    function roomScaleCorrection() {
        const m = visualizerState.roomMetrics;
        const own = visualizerState.customerSize;
        if (!m) return 1;
        let k = 1;
        if (own.height && m.height_seen) k = own.height / m.height_ft;
        else if (own.width && m.width_seen) k = own.width / m.width_ft;
        return Math.min(2.5, Math.max(0.4, k));
    }

    function correctedRoomGeometry() {
        const g = visualizerState.roomGeometry;
        if (!g) return null;
        const k = roomScaleCorrection();
        return { ...g, h: g.h * k, left: g.left * k, right: g.right * k, far: g.far * k, height: g.height * k };
    }

    // Width, length and ceiling height in feet; 0 where not known yet
    function getRoomSize() {
        const m = visualizerState.roomMetrics;
        const own = visualizerState.customerSize;
        const k = roomScaleCorrection();
        const pick = (key) => own[key] || (m ? Number((m[`${key}_ft`] * k).toFixed(1)) : 0);
        return { width: pick('width'), length: pick('length'), height: pick('height') };
    }

    // Where the sizes on a quote come from, so nobody orders tiles on a guess
    function roomSizeSource() {
        const own = visualizerState.customerSize;
        const count = [own.width, own.length, own.height].filter(Boolean).length;
        if (count === 3) return "customer's measurements";
        return count ? 'partly measured by customer' : 'estimated from photo';
    }

    function roomSizeSummary() {
        const { measured, size } = getRoomMeasurements();
        return measured ? `${size.width} x ${size.length} x ${size.height} ft (${roomSizeSource()})` : 'not measured';
    }

    // The one place room sizes are read from. Until the current room has been measured
    // everything is 0, never a placeholder or the previous room's size.
    function getRoomMeasurements() {
        const m = visualizerState.roomMetrics;
        const own = visualizerState.customerSize;
        const size = getRoomSize();
        const failed = visualizerState.roomStatus === 'failed';
        const round = (v) => Number(v.toFixed(1));
        const result = {
            size,
            measured: size.width > 0 && size.length > 0 && size.height > 0,
            fromCustomer: !!(own.width || own.length || own.height),
            statusText: failed ? 'Enter your room size' : 'Measuring room...',
            floorSqft: 0, visibleFloorSqft: 0, netWallSqft: 0, grossWallSqft: 0, openingsSqft: 0, skirtingFt: 0,
        };
        if (!result.measured) return result;

        // Walls seen in the photo; all four (less a door) when the customer gave the size instead
        const k = roomScaleCorrection();
        const walls = m ? m.walls : [
            { runs_along: 'width', openings_sqft: 21 }, { runs_along: 'width', openings_sqft: 0 },
            { runs_along: 'length', openings_sqft: 0 }, { runs_along: 'length', openings_sqft: 0 },
        ];
        walls.forEach(wall => {
            const gross = size[wall.runs_along] * size.height;
            result.grossWallSqft += gross;
            result.openingsSqft += Math.min(gross * 0.6, wall.openings_sqft * k * k);
        });
        result.floorSqft = round(size.width * size.length);
        result.visibleFloorSqft = m ? round(Math.min(result.floorSqft, m.visible_floor_sqft * k * k)) : 0;
        result.netWallSqft = round(result.grossWallSqft - result.openingsSqft);
        result.grossWallSqft = round(result.grossWallSqft);
        result.openingsSqft = round(result.openingsSqft);
        result.skirtingFt = round(Math.max(0, 2 * (size.width + size.length) - DOORWAY_FT));
        return result;
    }

    // ---- The quote: one calculation, shown in the BOQ tab, cost review, PDF and lead ----

    function quoteTile(surface) {
        return tileOn(surface) || materialsData[surface === 'wall' ? 1 : 0];
    }

    // How one size of tile is packed: tiles per box and the area a box covers
    function tileBox(w, h) {
        const key = `${Math.min(w, h)}x${Math.max(w, h)}`;
        const tileM2 = (w * h) / 1e6;
        const tilesPerBox = TILES_PER_BOX[key] || Math.max(1, Math.round(1.44 / tileM2));
        const sqftPerBox = Number((tileM2 * tilesPerBox * SQFT_PER_M2).toFixed(1));
        return { key, tilesPerBox, sqftPerBox };
    }

    function quoteBox(surface) {
        if (boxChoice) return tileBox(...boxChoice.split('x').map(Number));
        const mm = parseTileMM(quoteTile(surface).specs);
        return tileBox(mm.w, mm.h);
    }

    function quotedSurfaces(surface) {
        return surface === 'both' ? ['floor', 'wall'] : [surface === 'wall' ? 'wall' : 'floor'];
    }

    function quoteWastagePct(name) {
        if (wastageChoice) return wastageChoice;
        const isWall = name === 'wall';
        const slab = isWall ? visualizerState.wallSlab : visualizerState.slab;
        const layout = isWall ? visualizerState.wallPattern : visualizerState.pattern;
        return !slab && CUT_HEAVY_LAYOUTS.includes(layout) ? 15 : 10;
    }

    // surface: 'floor', 'wall' or 'both'
    function calculateEstimate(surface) {
        const room = getRoomMeasurements();
        const estimate = { room, surface, wastageText: '', floor: null, wall: null, netSqft: 0, grossSqft: 0, boxes: 0, tiles: 0, tileCost: 0 };

        quotedSurfaces(surface).forEach(name => {
            const tile = quoteTile(name);
            const box = quoteBox(name);
            const wastagePct = quoteWastagePct(name);
            const net = name === 'wall' ? room.netWallSqft : room.floorSqft;
            const gross = Math.round(net * (1 + wastagePct / 100));
            const boxes = Math.ceil(gross / box.sqftPerBox);
            const part = { tile, box, wastagePct, net, gross, boxes, tiles: boxes * box.tilesPerBox, cost: Math.round(boxes * box.sqftPerBox * tile.price) };
            estimate[name] = part;
            estimate.netSqft += part.net;
            estimate.grossSqft += part.gross;
            estimate.boxes += part.boxes;
            estimate.tiles += part.tiles;
            estimate.tileCost += part.cost;
        });

        const { floor, wall } = estimate;
        estimate.wastageText = floor && wall && floor.wastagePct !== wall.wastagePct
            ? `Floor +${floor.wastagePct}% · Wall +${wall.wastagePct}%`
            : `+${(floor || wall).wastagePct}%`;

        const netM2 = estimate.netSqft / SQFT_PER_M2;
        estimate.netSqft = Number(estimate.netSqft.toFixed(1));
        estimate.adhesiveBags = netM2 > 0 ? Math.ceil(netM2 / 3.5) + 1 : 0;
        estimate.adhesiveCost = estimate.adhesiveBags * 450;
        estimate.groutKg = Number((netM2 * 0.14).toFixed(1));
        estimate.groutCost = Math.round(estimate.groutKg * 120);
        estimate.skirtingFt = estimate.floor ? room.skirtingFt : 0;
        estimate.skirtingPcs = Math.ceil((estimate.skirtingFt / FT_PER_M) / 2.4);
        estimate.skirtingCost = estimate.skirtingPcs * 650;
        estimate.subtotal = estimate.tileCost + estimate.adhesiveCost + estimate.groutCost + estimate.skirtingCost;
        estimate.gst = Math.round(estimate.subtotal * 0.18);
        estimate.shipping = netM2 > 0 ? 1500 : 0;
        estimate.total = estimate.subtotal + estimate.gst + estimate.shipping;
        return estimate;
    }

    const rupees = (amount) => `₹${amount.toLocaleString('en-IN')}`;
    function setText(id, text) {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    }

    // Shows which box size and wastage the quote uses
    function updateQuoteOptionsUI(estimate) {
        const parts = quotedSurfaces(estimate.surface).map(name => estimate[name]);
        const boxes = parts.map(part => part.box);
        document.querySelectorAll('.boq-format-btn[data-format]').forEach(b => {
            b.classList.toggle('active', boxes.some(box => box.key === b.dataset.format));
        });
        document.querySelectorAll('.boq-format-btn[data-waste]').forEach(b => {
            b.classList.toggle('active', parts.some(part => part.wastagePct === parseInt(b.dataset.waste, 10)));
        });
        setText('calc-format-label', [...new Set(boxes.map(box => `${box.key} mm (${box.sqftPerBox} sqft/box)`))].join(' + '));
        setText('boq-wastage-label', estimate.wastageText);
        setText('calc-wastage-label', estimate.wastageText);
    }

    function updateBOQCalculator() {
        const estimate = calculateEstimate(tiledSurfaces());
        const { room } = estimate;
        const area = (sqft) => room.measured ? `${sqft} sq.ft (${(sqft / SQFT_PER_M2).toFixed(1)} m²)` : room.statusText;

        // Summary cards describe the whole room, whichever surface is being tiled
        setText('boq-net-floor-sqft', area(room.floorSqft));
        setText('boq-gross-floor-sqft', room.visibleFloorSqft ? `${room.visibleFloorSqft} sq.ft of it shows in the photo` : '--');
        setText('boq-net-wall-sqft', area(room.netWallSqft));
        setText('boq-gross-wall-sqft', `Before openings: ${room.grossWallSqft} sq.ft`);
        setText('boq-skirting-run', `${room.skirtingFt} lin.ft (${(room.skirtingFt / FT_PER_M).toFixed(1)} m)`);
        setText('boq-skirting-strips', `${Math.ceil((room.skirtingFt / FT_PER_M) / 2.4)} pcs (2.4m length)`);
        setText('boq-openings-sqft', `${room.openingsSqft} sq.ft`);

        const covered = quotedSurfaces(estimate.surface).reduce((sum, name) => sum + estimate[name].boxes * estimate[name].box.sqftPerBox, 0);
        setText('boq-res-boxes', `${estimate.boxes} Boxes (${covered.toFixed(1)} sq.ft)`);
        setText('boq-res-units', `${estimate.tiles} Tiles`);
        setText('boq-res-adhesive', `${estimate.adhesiveBags} Bags (20kg Polymer)`);
        setText('boq-res-grout', `${estimate.groutKg.toFixed(1)} kg (Epoxy Resin)`);
        setText('boq-res-skirting', estimate.skirtingPcs > 0 ? `${estimate.skirtingPcs} Strips (2.4m each)` : (room.measured ? '0 Strips (Wall Only)' : '--'));
        setText('boq-res-cost', rupees(estimate.subtotal));

        updateRoomSizeCards(room);
        updateCostCalculator();
    }

    // ---- "Room size" card, shown in the BOQ tab and the cost review ----

    const ROOM_SIZE_FIELDS = [
        { key: 'width', label: 'Width (ft)', min: 3, max: 100 },
        { key: 'length', label: 'Length (ft)', min: 3, max: 100 },
        { key: 'height', label: 'Ceiling (ft)', min: 6, max: 40 },
    ];

    function initRoomSizeCards() {
        document.querySelectorAll('.room-size-card').forEach(card => {
            card.innerHTML = `
                <div class="room-size-head"><h4>Room size</h4><span class="room-size-badge"></span></div>
                <div class="room-size-fields">${ROOM_SIZE_FIELDS.map(f => `
                    <label>${f.label}<input type="number" class="room-size-input" inputmode="decimal" step="0.1"
                        min="${f.min}" max="${f.max}" data-size="${f.key}"></label>`).join('')}
                </div>
                <p class="room-size-note"></p>
                <button type="button" class="room-size-reset">Back to photo estimate</button>`;

            card.querySelectorAll('.room-size-input').forEach(input => {
                const field = ROOM_SIZE_FIELDS.find(f => f.key === input.dataset.size);
                input.addEventListener('input', () => {
                    const value = parseFloat(input.value);
                    const ok = value >= field.min && value <= field.max;
                    input.classList.toggle('invalid', input.value.trim() !== '' && !ok);
                    setCustomerSize({ [field.key]: ok ? value : null });
                });
                input.addEventListener('blur', () => {
                    input.classList.remove('invalid');
                    updateBOQCalculator();
                });
                input.addEventListener('keydown', (e) => { if (e.key === 'Enter') input.blur(); });
            });
            card.querySelector('.room-size-reset').addEventListener('click', () => {
                setCustomerSize({ width: null, length: null, height: null });
            });
        });
    }

    function setCustomerSize(change) {
        const before = roomScaleCorrection();
        Object.assign(visualizerState.customerSize, change);
        updateBOQCalculator();
        // A new scale changes how big the tiles look in the photo too
        if (Math.abs(roomScaleCorrection() - before) > 0.005 && (activeFloorTile || activeWallTile)) {
            debouncedVisualize(700);
        }
    }

    function updateRoomSizeCards(room) {
        const m = visualizerState.roomMetrics;
        const own = visualizerState.customerSize;
        const measuring = !m && visualizerState.roomStatus === 'measuring';
        let badge = 'From your photo';
        let note = 'An estimate from one photo, as far back as the camera. Please measure before ordering, and correct anything that is off.';
        if (measuring) {
            badge = 'Measuring…';
            note = 'Working out the room size from the photo.';
        } else if (!m) {
            badge = room.measured ? 'Your measurements' : 'Needed';
            note = room.measured
                ? 'The quote uses the sizes you entered, with all four walls counted.'
                : "This photo couldn't be measured. Enter your room size to get a quote.";
        } else if (room.fromCustomer) {
            const all = own.width && own.length && own.height;
            badge = all ? 'Your measurements' : 'Partly yours';
            note = all ? 'The quote uses the sizes you entered.' : 'Sizes you entered are used as they are; the others are still estimates.';
        } else if (m.confidence !== 'good') {
            badge = 'Rough guess';
            note = 'This photo is hard to measure, so this is only a rough guess. Please enter your own sizes.';
        }

        document.querySelectorAll('.room-size-card').forEach(card => {
            card.querySelector('.room-size-badge').textContent = badge;
            card.querySelector('.room-size-note').textContent = note;
            card.querySelector('.room-size-reset').style.display = m && room.fromCustomer ? '' : 'none';
            card.querySelectorAll('.room-size-input').forEach(input => {
                input.disabled = measuring;
                input.classList.toggle('own', !!own[input.dataset.size]);
                if (input !== document.activeElement) input.value = room.size[input.dataset.size] || '';
            });
        });
    }
    initRoomSizeCards();

    // Attach Reset buttons
    const resetBtn = document.getElementById('toolbar-reset');
    if (resetBtn) resetBtn.addEventListener('click', resetToOriginalRoom);

    const btnCatalogReset = document.getElementById('btn-catalog-reset');
    if (btnCatalogReset) btnCatalogReset.addEventListener('click', resetToOriginalRoom);

    const resetLayoutBtn = document.getElementById('reset-layout-btn');
    if (resetLayoutBtn) resetLayoutBtn.addEventListener('click', resetAllLayouts);

    // Switches both the Materials and Layout tabs between the floor and the walls
    function setActiveSurface(surface) {
        visualizerState.target = surface;
        document.querySelectorAll('.surface-toggle-btn').forEach(btn => {
            const on = btn.dataset.surface === surface;
            btn.classList.toggle('active', on);
            btn.style.background = on ? '#6366f1' : 'transparent';
            btn.style.color = on ? '#ffffff' : 'var(--text-muted)';
        });
        setText('catalog-header-title', surface === 'wall' ? 'Select Wall Tiles & Marble' : 'Select Flooring');
        setText('catalog-header-desc', surface === 'wall' ? 'Choose vertical wall tiles, marble & panels' : 'Choose premium floor tiles or planks');
        syncSlidersUI();
    }

    document.querySelectorAll('.surface-toggle-btn').forEach(btn => {
        btn.addEventListener('click', () => setActiveSurface(btn.dataset.surface));
    });

    // --- Google Drive tiles: the saved ones load with the page, "Sync Drive" looks for new ones ---
    const isDriveTile = (tile) => tile.id.startsWith('drive-');

    function showDriveTiles(tiles) {
        tiles.forEach(tile => {
            const known = materialsData.findIndex(m => m.id === tile.id);
            if (known >= 0) materialsData[known] = tile;
            else materialsData.push(tile);
        });
        document.querySelector('[data-filter="drive"]').textContent = `☁️ Drive Studio (${materialsData.filter(isDriveTile).length})`;
        populateMaterials(currentMaterialFilter);
    }

    callServer('/api/catalog')
        .then(data => showDriveTiles(data.tiles))
        .catch(err => console.warn('Drive tiles could not be loaded:', err));

    const btnSyncDrive = document.getElementById('btn-sync-drive');
    btnSyncDrive.addEventListener('click', async () => {
        const label = btnSyncDrive.querySelector('span');
        label.textContent = 'Syncing...';
        btnSyncDrive.disabled = true;
        try {
            const data = await callServer('/api/catalog/sync', { method: 'POST' });
            showDriveTiles(data.tiles);
            alert(data.message);
        } catch (err) {
            console.error('Drive sync failed:', err);
            alert(explain(err, 'Could not sync with Google Drive. Please check your connection and try again.'));
        } finally {
            label.textContent = 'Sync Drive';
            btnSyncDrive.disabled = false;
        }
    });

    // Toggle Workspace views
    const designModeBtn = document.getElementById('mode-design-btn');
    const compareModeBtn = document.getElementById('mode-compare-btn');
    if (designModeBtn) {
        designModeBtn.addEventListener('click', () => toggleCompareMode(false));
    }
    if (compareModeBtn) {
        compareModeBtn.addEventListener('click', () => toggleCompareMode(true));
    }

    // --- Developer tools: the screens dock and the pipeline inspector ---
    // Hidden unless the server was started with DEV_TOOLS=1 (or "run.bat dev")
    callServer('/health').then(({ dev_tools }) => {
        document.querySelectorAll('.dev-only').forEach(el => { el.hidden = !dev_tools; });
    }).catch(() => {});

    const pipelineModal = document.getElementById('pipeline-modal');
    const pipelineMessage = document.getElementById('pipeline-loading');
    const pipelineContent = document.getElementById('pipeline-content');
    const pipelineWorking = pipelineMessage.innerHTML;

    document.getElementById('close-pipeline-modal').addEventListener('click', () => {
        pipelineModal.style.display = 'none';
    });
    document.getElementById('toolbar-debug-pipeline').addEventListener('click', async () => {
        pipelineModal.style.display = 'flex';
        pipelineMessage.innerHTML = pipelineWorking;
        pipelineMessage.style.display = 'block';
        pipelineContent.style.display = 'none';
        try {
            const formData = new FormData();
            formData.append('room', cachedRoomBlob || await imageToBlob(imageCache.roomImage), 'room.jpg');
            if (activeFloorTile) {
                formData.append('tile', await loadTileFile(activeFloorTile, await loadTileImage(activeFloorTile)), 'tile.jpg');
            }
            const data = await callServer('/api/debug_pipeline', { method: 'POST', body: formData });
            document.getElementById('pipeline-montage-img').src = data.montage;
            pipelineMessage.style.display = 'none';
            pipelineContent.style.display = 'block';
        } catch (err) {
            console.error('Pipeline inspection failed:', err);
            pipelineMessage.textContent = explain(err, 'The inspection failed. Please try again.');
        }
    });

    document.getElementById('all-rooms-btn').addEventListener('click', () => showScreen('screen-dashboard'));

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
    const handleUploadedFile = (file) => {
        if (!file) return;
        
        showScreen('screen-workspace');
        loadRoom({
            id: 'custom-room',
            name: 'Custom Room Workspace',
            sub: 'User-uploaded custom room configuration',
            baseScale: 1.0
        }, file);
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
    function showPanelTab(tabId) {
        document.querySelectorAll('.panel-nav-tab').forEach(t => {
            t.classList.toggle('active', t.dataset.tab === tabId);
        });
        document.querySelectorAll('.panel-tab-content').forEach(c => {
            c.classList.toggle('active-tab', c.id === tabId);
        });

        // On phones the whole page scrolls, so start each tab at its top instead of
        // wherever the previous tab had been scrolled to
        if (!stackedLayout.matches) return;
        const contentTop = document.getElementById(tabId).getBoundingClientRect().top;
        const tabsBottom = document.querySelector('.panel-nav').getBoundingClientRect().bottom;
        if (contentTop < tabsBottom) {
            window.scrollBy({ top: contentTop - tabsBottom - 12, behavior: 'instant' });
        }
    }
    document.querySelectorAll('.panel-nav-tab').forEach(tab => {
        tab.addEventListener('click', () => showPanelTab(tab.dataset.tab));
    });

    // --- Pricing Calculator & Lead form ---
    // Which surfaces have a new tile; with none, the quote shows the floor as an example
    function tiledSurfaces() {
        return activeWallTile ? (activeFloorTile ? 'both' : 'wall') : 'floor';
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
        renderQuoteMaterialsContainer();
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
    function layoutName(surface) {
        const isWall = surface === 'wall';
        if (isWall ? visualizerState.wallSlab : visualizerState.slab) return 'Slab / Bookmatch';
        return PATTERN_LABELS[isWall ? visualizerState.wallPattern : visualizerState.pattern] || 'Grid';
    }

    function initBOQControls() {
        // Format buttons in both Tab 4 and Screen 4
        document.querySelectorAll('.boq-format-btn[data-format]').forEach(btn => {
            btn.addEventListener('click', () => {
                const fmt = btn.dataset.format;
                if (!fmt) return;
                boxChoice = fmt;
                updateBOQCalculator();
            });
        });

        // Wastage buttons in both Tab 4 and Screen 4
        document.querySelectorAll('.boq-format-btn[data-waste]').forEach(btn => {
            btn.addEventListener('click', () => {
                const waste = parseInt(btn.dataset.waste, 10);
                if (!waste) return;
                wastageChoice = waste;
                updateBOQCalculator();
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
        const estimate = calculateEstimate(activeCalcSurface);
        const { room, floor, wall } = estimate;
        const both = activeCalcSurface === 'both';
        updateQuoteOptionsUI(estimate);

        currentEstimate = {
            netSqft: estimate.netSqft,
            boxes: estimate.boxes,
            adhesiveBags: estimate.adhesiveBags,
            total: estimate.total,
        };

        if (!room.measured) {
            setText('calc-net-sqft', room.statusText);
        } else if (both) {
            setText('calc-net-sqft', `${estimate.netSqft} sq.ft (${floor.net} Flr + ${wall.net} Wall)`);
        } else {
            setText('calc-net-sqft', `${estimate.netSqft} sq.ft (${(estimate.netSqft / SQFT_PER_M2).toFixed(1)} m²)`);
        }
        setText('calc-gross-sqft', `With wastage: ${estimate.grossSqft} sq.ft (${estimate.wastageText})`);

        if (both) {
            setText('result-boxes', `${estimate.boxes} Boxes (Floor: ${floor.boxes} · Wall: ${wall.boxes})`);
            setText('calc-tiles-note', `${estimate.tiles.toLocaleString()} Tiles (${floor.tiles} Floor · ${wall.tiles} Wall)`);
        } else {
            const part = floor || wall;
            setText('result-boxes', part.boxes ? `${part.boxes} Boxes (${(part.boxes * part.box.sqftPerBox).toFixed(1)} sq.ft)` : '-- Boxes');
            setText('calc-tiles-note', `${part.tiles.toLocaleString()} Individual Tiles`);
        }

        setText('calc-adhesive-val', `${estimate.adhesiveBags} Bags (20kg)`);
        setText('calc-grout-val', `${estimate.groutKg.toFixed(1)} kg Epoxy Resin`);
        setText('calc-skirting-val', estimate.skirtingFt > 0 ? `${estimate.skirtingFt} lin.ft` : (room.measured ? 'None (Wall Only)' : '--'));
        setText('calc-skirting-strips', estimate.skirtingPcs > 0 ? `${estimate.skirtingPcs} pcs (2.4m length)` : '--');

        const rowSkirting = document.getElementById('row-skirting-cost');
        if (rowSkirting) rowSkirting.style.display = estimate.skirtingPcs > 0 ? 'flex' : 'none';
        const rowWallCost = document.getElementById('row-wall-tile-cost');
        if (rowWallCost) rowWallCost.style.display = both ? 'flex' : 'none';
        setText('label-tile-supply', floor ? 'Floor Tile Supply' : 'Wall Tile Supply');
        setText('result-cost', rupees((floor || wall).cost));
        if (both) setText('result-wall-cost', rupees(wall.cost));

        setText('result-adhesive-cost', rupees(estimate.adhesiveCost));
        setText('result-grout-cost', rupees(estimate.groutCost));
        setText('result-skirting-cost', rupees(estimate.skirtingCost));
        setText('result-subtotal', rupees(estimate.subtotal));
        setText('result-gst', rupees(estimate.gst));
        setText('result-shipping', rupees(estimate.shipping));
        setText('result-total', rupees(estimate.total));
    }

    document.getElementById('btn-print-quote').addEventListener('click', async () => {
        if (!getRoomMeasurements().measured) {
            alert(visualizerState.roomStatus === 'failed'
                ? 'This room could not be measured. Please enter your room size, then print the quote.'
                : 'This room is still being measured. Please try again in a few seconds.');
            return;
        }
        try {
            fillPrintedQuote();
            // Print only once every picture on the page is ready
            const pictures = [...document.querySelectorAll('#printable-pdf-quote img')];
            await Promise.all(pictures.map(img => img.decode().catch(() => {})));
            window.print();
        } catch (err) {
            console.error('Quote printing failed:', err);
            alert('The quote could not be prepared. Please reload the page and try again.');
        }
    });

    function fillPrintedQuote() {
        setText('pdf-quote-id', 'BSY-' + new Date().getFullYear() + '-' + Math.floor(1000 + Math.random() * 9000));
        setText('pdf-date', new Date().toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' }));
        [['name', 'Valued Client'], ['phone', '--'], ['email', '--'], ['city', '--']].forEach(([field, blank]) => {
            setText(`pdf-client-${field}`, document.getElementById(`form-${field}`).value.trim() || blank);
        });

        const estimate = calculateEstimate(activeCalcSurface);
        const { room, floor, wall } = estimate;
        const both = floor && wall;
        const { width, length, height } = room.size;
        setText('pdf-target', both ? 'Floor & Wall Tiling (Both Surfaces)' : (wall ? 'Wall Cladding & Tiles' : 'Flooring Tiles & Planks'));
        setText('pdf-room-dims', `${width} ft × ${length} ft (Height: ${height} ft) · ${roomSizeSource()}`);
        const boxText = [...new Set([floor, wall].filter(Boolean).map(part => part.box.key))].join(' + ');
        const allowance = `Format: ${boxText} (${estimate.wastageText} Allowance)`;
        if (both) {
            setText('pdf-net-sqft', `Floor: ${floor.net} sq.ft | Wall: ${wall.net} sq.ft (Total: ${estimate.netSqft} sq.ft)`);
            setText('pdf-pattern-name', `Floor: ${layoutName('floor')} · Wall: ${layoutName('wall')} · ${allowance}`);
        } else {
            setText('pdf-net-sqft', floor ? `${floor.net} sq.ft (Floor Area)` : `${wall.net} sq.ft (Net Wall Cladding)`);
            setText('pdf-pattern-name', `${layoutName(floor ? 'floor' : 'wall')} · ${allowance}`);
        }

        document.getElementById('pdf-rendered-img').src = canvas.toDataURL('image/jpeg', 0.92);
        document.getElementById('pdf-visual-grid').classList.toggle('dual-tiles', !!both);
        ['floor', 'wall'].forEach(surface => {
            const part = estimate[surface];
            const swatch = document.getElementById(`pdf-${surface}-swatch-box`);
            swatch.style.display = part ? 'block' : 'none';
            if (!part) return;
            swatch.querySelector('.pdf-box-label').textContent = quoteTileLabel(surface);
            swatch.querySelector('img').src = part.tile.img;
            swatch.querySelector('h3').textContent = `${part.tile.brand} - ${part.tile.name}`;
            swatch.querySelector('p').textContent = `${part.tile.specs} · Layout: ${layoutName(surface)}`;
            swatch.querySelector('.pdf-tile-price').textContent = `₹${part.tile.price} / sq.ft`;
        });

        const rows = [];
        ['floor', 'wall'].forEach(surface => {
            const part = estimate[surface];
            if (!part) return;
            rows.push([`<strong>${surface === 'wall' ? 'Wall' : 'Floor'} Tile: ${part.tile.brand} - ${part.tile.name}</strong>`, `${part.tile.specs} · ${layoutName(surface)}`,
                `${+(part.boxes * part.box.sqftPerBox).toFixed(1)} sq.ft (${part.boxes} Boxes / ${part.tiles} Tiles)`, `₹${part.tile.price} / sq.ft`, part.cost]);
        });
        rows.push(['Tile Thinset Adhesive (20kg Bags)', 'High Bond Polymer Modified', `${estimate.adhesiveBags} Bags`, '₹450 / Bag', estimate.adhesiveCost]);
        rows.push(['Epoxy / Polymer Grout (kg)', 'Matching Joint Filler', `${estimate.groutKg.toFixed(1)} kg`, '₹120 / kg', estimate.groutCost]);
        if (estimate.skirtingPcs > 0) {
            rows.push(['MDF Baseboard Skirting Strips', '2.4m Moisture Resistant (Bullnose)', `${estimate.skirtingPcs} Strips (${estimate.skirtingFt} lin.ft)`, '₹650 / Strip', estimate.skirtingCost]);
        }
        document.querySelector('.pdf-bom-table tbody').innerHTML = rows.map(([item, spec, quantity, rate, cost], i) => `
            <tr>
                <td>${i + 1}</td><td>${item}</td><td>${spec}</td><td>${quantity}</td><td>${rate}</td>
                <td style="text-align:right;">${rupees(cost)}</td>
            </tr>`).join('');

        setText('pdf-subtotal', rupees(estimate.subtotal));
        setText('pdf-gst', rupees(estimate.gst));
        setText('pdf-shipping', rupees(estimate.shipping));
        setText('pdf-grand-total', rupees(estimate.total));
    }

    const quoteTileLabel = (surface) =>
        `${surface === 'wall' ? 'WALL' : 'FLOOR'} TILE ${tileOn(surface) ? 'MATERIAL' : '(EXAMPLE, NONE CHOSEN YET)'}`;

    function renderQuoteMaterialsContainer() {
        document.getElementById('quote-materials-container').innerHTML = quotedSurfaces(activeCalcSurface).map(surface => {
            const tile = quoteTile(surface);
            return `
            <div class="selected-material-card-large">
                <img src="${tile.img}" alt="${tile.name}">
                <div>
                    <span style="font-size:10px; font-weight:700; color:var(--primary); text-transform:uppercase;">${quoteTileLabel(surface)}</span>
                    <h3 style="font-size:15px; font-weight:700; margin:2px 0;">${tile.brand} - ${tile.name}</h3>
                    <p style="font-size:12px; color:var(--text-muted); margin: 2px 0 4px;">${tile.specs} | Layout: ${layoutName(surface)}</p>
                    <span style="font-size:14px; font-weight:700; color: var(--primary);">₹${tile.price} / sq.ft</span>
                </div>
            </div>`;
        }).join('');
    }

    function updateCostEstimator() {
        if (!userManuallySelectedCalcSurface) {
            setCalcSurface(tiledSurfaces());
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
                
                const payload = {
                    name: document.getElementById('form-name')?.value?.trim() || '',
                    phone: document.getElementById('form-phone')?.value?.trim() || '',
                    email: document.getElementById('form-email')?.value?.trim() || '',
                    city: document.getElementById('form-city')?.value?.trim() || '',
                    surface_mode: activeCalcSurface || 'floor',
                    floor_tile: activeFloorTile ? `${activeFloorTile.brand} - ${activeFloorTile.name}` : '',
                    wall_tile: activeWallTile ? `${activeWallTile.brand} - ${activeWallTile.name}` : '',
                    room_size: roomSizeSummary(),
                    net_sqft: currentEstimate.netSqft,
                    total_boxes: currentEstimate.boxes,
                    adhesive_bags: currentEstimate.adhesiveBags,
                    estimated_total_inr: currentEstimate.total,
                };

                callServer('/api/leads', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                })
                .then((data) => {
                    document.getElementById('ref-id-display').textContent = data.ref_id;
                    leadForm.reset();
                    showScreen('screen-success');
                })
                .catch((err) => {
                    console.error('Lead submission error:', err);
                    alert(explain(err, 'Could not submit quote request. Please check your connection and try again.'));
                })
                .finally(() => {
                    submitBtn.disabled = false;
                    submitBtn.innerHTML = originalText;
                });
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

    let lastViewport = { width: window.innerWidth, height: window.innerHeight };
    window.addEventListener('resize', () => {
        // Phone browsers also fire this when their address bar slides in or out.
        // Redrawing then would make the photo jump while scrolling.
        const { innerWidth: width, innerHeight: height } = window;
        if (width === lastViewport.width && Math.abs(height - lastViewport.height) < 150) return;
        lastViewport = { width, height };
        if (currentScreen === 'screen-workspace') {
            resizeCanvasToFit();
            renderVisualizer();
        }
    });

    // Initializations
    initDynamicUI();
    renderCuratedStylePacks();

    // Support deep-linking from buildsy.in product pages (?tile=<id>&surface=floor|wall)
    const urlParams = new URLSearchParams(window.location.search);
    const paramSurface = urlParams.get('surface');
    if (paramSurface === 'wall' || paramSurface === 'floor') {
        setActiveSurface(paramSurface);
    }
    const paramTileId = urlParams.get('tile');
    if (paramTileId) {
        const matchedTile = materialsData.find(t => t.id === paramTileId);
        if (matchedTile) {
            selectTile(matchedTile);
            showScreen('screen-workspace');
        }
    }

    loadRoom(roomsData[0]);
});
