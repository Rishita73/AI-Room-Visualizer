/*
 * The quote's arithmetic: room areas, tile boxes, materials and totals.
 * The page (app.js) and the tests (tests/quote.test.js) both use this file,
 * so the numbers the tests check are the numbers customers see.
 */
(function (root) {
    'use strict';

    const SQFT_PER_M2 = 10.7639;
    const FT_PER_M = 3.28084;
    const DOORWAY_FT = 3;             // skirting skips one doorway
    const TILES_PER_BOX = { '200x1200': 5, '300x600': 8, '600x600': 4, '600x1200': 2 };
    const CUT_HEAVY_LAYOUTS = ['diagonal', 'diagonal_brick', 'herringbone', 'chevron', 'basketweave', 'windmill'];

    // A room whose size the customer typed in, with no photo to show its walls: four walls, one door
    const FOUR_WALLS = [
        { runs_along: 'width', openings_sqft: 21 }, { runs_along: 'width', openings_sqft: 0 },
        { runs_along: 'length', openings_sqft: 0 }, { runs_along: 'length', openings_sqft: 0 },
    ];

    const PRICES = { adhesiveBag: 450, groutPerKg: 120, skirtingPiece: 650, shipping: 1500 };
    const GST_RATE = 0.18;
    const SQM_PER_ADHESIVE_BAG = 3.5;
    const GROUT_KG_PER_SQM = 0.14;
    const SKIRTING_PIECE_M = 2.4;

    const round1 = (value) => Number(value.toFixed(1));

    // Floor, wall and skirting areas. size: width, length and height in feet. walls: the walls seen in
    // the photo. scale: the correction from the customer's own measurements, applied to the photo's areas.
    function roomAreas(size, walls, scale = 1, visibleFloorSqft = 0) {
        let gross = 0;
        let openings = 0;
        walls.forEach(wall => {
            const wallSqft = size[wall.runs_along] * size.height;
            gross += wallSqft;
            openings += Math.min(wallSqft * 0.6, wall.openings_sqft * scale * scale);
        });
        const floorSqft = round1(size.width * size.length);
        return {
            floorSqft,
            visibleFloorSqft: visibleFloorSqft ? round1(Math.min(floorSqft, visibleFloorSqft * scale * scale)) : 0,
            netWallSqft: round1(gross - openings),
            grossWallSqft: round1(gross),
            openingsSqft: round1(openings),
            skirtingFt: round1(Math.max(0, 2 * (size.width + size.length) - DOORWAY_FT)),
        };
    }

    // How one size of tile is packed: tiles per box and the area a box covers
    function tileBox(w, h) {
        const key = `${Math.min(w, h)}x${Math.max(w, h)}`;
        const tileM2 = (w * h) / 1e6;
        const tilesPerBox = TILES_PER_BOX[key] || Math.max(1, Math.round(1.44 / tileM2));
        const sqftPerBox = Number((tileM2 * tilesPerBox * SQFT_PER_M2).toFixed(1));
        return { key, tilesPerBox, sqftPerBox };
    }

    // Extra tiles bought for cutting: more for layouts with many angled cuts, unless laid as slabs
    function wastagePct(layout, slab) {
        return !slab && CUT_HEAVY_LAYOUTS.includes(layout) ? 15 : 10;
    }

    // room: the areas from roomAreas. parts: one { name: 'floor' or 'wall', tile: { price per sq.ft },
    // box: from tileBox, wastagePct } for each surface being quoted, floor first.
    function estimate(room, parts) {
        const result = { room, wastageText: '', floor: null, wall: null, netSqft: 0, grossSqft: 0, boxes: 0, tiles: 0, tileCost: 0 };

        parts.forEach(({ name, tile, box, wastagePct }) => {
            const net = name === 'wall' ? room.netWallSqft : room.floorSqft;
            const gross = Math.round(net * (1 + wastagePct / 100));
            const boxes = Math.ceil(gross / box.sqftPerBox);
            // Tiles are sold in whole boxes, so the customer pays for every box they take home
            const part = { tile, box, wastagePct, net, gross, boxes, tiles: boxes * box.tilesPerBox, cost: Math.round(boxes * box.sqftPerBox * tile.price) };
            result[name] = part;
            result.netSqft += part.net;
            result.grossSqft += part.gross;
            result.boxes += part.boxes;
            result.tiles += part.tiles;
            result.tileCost += part.cost;
        });

        const { floor, wall } = result;
        result.wastageText = floor && wall && floor.wastagePct !== wall.wastagePct
            ? `Floor +${floor.wastagePct}% · Wall +${wall.wastagePct}%`
            : `+${(floor || wall).wastagePct}%`;

        const netM2 = result.netSqft / SQFT_PER_M2;
        result.netSqft = round1(result.netSqft);
        result.adhesiveBags = netM2 > 0 ? Math.ceil(netM2 / SQM_PER_ADHESIVE_BAG) + 1 : 0;
        result.adhesiveCost = result.adhesiveBags * PRICES.adhesiveBag;
        result.groutKg = round1(netM2 * GROUT_KG_PER_SQM);
        result.groutCost = Math.round(result.groutKg * PRICES.groutPerKg);
        result.skirtingFt = floor ? room.skirtingFt : 0;
        result.skirtingPcs = Math.ceil((result.skirtingFt / FT_PER_M) / SKIRTING_PIECE_M);
        result.skirtingCost = result.skirtingPcs * PRICES.skirtingPiece;
        result.subtotal = result.tileCost + result.adhesiveCost + result.groutCost + result.skirtingCost;
        result.gst = Math.round(result.subtotal * GST_RATE);
        result.shipping = netM2 > 0 ? PRICES.shipping : 0;
        result.total = result.subtotal + result.gst + result.shipping;
        return result;
    }

    const Quote = { SQFT_PER_M2, FT_PER_M, FOUR_WALLS, roomAreas, tileBox, wastagePct, estimate };
    if (typeof module === 'object' && module.exports) module.exports = Quote;
    else root.Quote = Quote;
})(typeof window !== 'undefined' ? window : globalThis);
