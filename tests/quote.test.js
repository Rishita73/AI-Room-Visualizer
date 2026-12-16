// The quote's arithmetic (quote.js). pytest runs this file; on its own: node --test tests/
const test = require('node:test');
const assert = require('node:assert/strict');
const Quote = require('../quote.js');

const KITCHEN = Quote.roomAreas({ width: 14, length: 12.5, height: 8.6 }, Quote.FOUR_WALLS);
const part = (name, price, w = 600, h = 600, wastagePct = 10) =>
    ({ name, tile: { price }, box: Quote.tileBox(w, h), wastagePct });

test('a room typed in by the customer: floor, walls less a door, and skirting less a doorway', () => {
    assert.deepEqual(KITCHEN, {
        floorSqft: 175, visibleFloorSqft: 0,
        grossWallSqft: 455.8, openingsSqft: 21, netWallSqft: 434.8,
        skirtingFt: 50,
    });
});

test('a 14 × 12.5 ft floor in ₹62 tiles gives the figures on the cost screen', () => {
    const quote = Quote.estimate(KITCHEN, [part('floor', 62)]);
    assert.equal(quote.netSqft, 175);
    assert.equal(quote.grossSqft, 193);          // +10% for cutting
    assert.equal(quote.boxes, 13);               // 15.5 sq.ft a box
    assert.equal(quote.tiles, 52);
    assert.equal(quote.tileCost, 12493);         // 13 boxes × 15.5 sq.ft × ₹62
    assert.equal(quote.adhesiveBags, 6);
    assert.equal(quote.adhesiveCost, 2700);
    assert.equal(quote.groutKg, 2.3);
    assert.equal(quote.groutCost, 276);
    assert.equal(quote.skirtingFt, 50);
    assert.equal(quote.skirtingPcs, 7);
    assert.equal(quote.skirtingCost, 4550);
    assert.equal(quote.subtotal, 20019);
    assert.equal(quote.gst, 3603);
    assert.equal(quote.shipping, 1500);
    assert.equal(quote.total, 25122);
    assert.equal(quote.wastageText, '+10%');
});

test('box sizes: tiles per box and the area a box covers', () => {
    const boxes = {
        '600x600': [4, 15.5], '600x1200': [2, 15.5], '200x1200': [5, 12.9], '300x600': [8, 15.5],
        '800x800': [2, 13.8],                    // not in the table: about 1.44 m² a box
    };
    for (const [size, [tilesPerBox, sqftPerBox]] of Object.entries(boxes)) {
        const [w, h] = size.split('x').map(Number);
        assert.deepEqual(Quote.tileBox(w, h), { key: size, tilesPerBox, sqftPerBox }, size);
    }
    assert.deepEqual(Quote.tileBox(1200, 600), Quote.tileBox(600, 1200), 'a tile turned sideways is the same box');
});

test('tiles are sold in whole boxes, and the boxes always cover the area', () => {
    for (const [w, h] of [[600, 600], [600, 1200], [200, 1200], [300, 600]]) {
        for (let sqft = 1; sqft <= 800; sqft += 7) {
            const { floor } = Quote.estimate({ floorSqft: sqft, skirtingFt: 0 }, [part('floor', 100, w, h)]);
            assert.ok(Number.isInteger(floor.boxes));
            assert.ok(floor.boxes * floor.box.sqftPerBox >= floor.gross, `${sqft} sq.ft in ${w}x${h}`);
            assert.ok((floor.boxes - 1) * floor.box.sqftPerBox < floor.gross, `no spare box for ${sqft} sq.ft`);
            // The amount is what a printed row shows: full-box quantity × price
            assert.equal(floor.cost, Math.round(floor.boxes * floor.box.sqftPerBox * 100));
        }
    }
});

test('the totals always add up', () => {
    for (const [width, length, height, floorPrice, wallPrice] of [[8, 6, 8, 45, 80], [20, 15, 10, 175, 62], [11.3, 9.7, 9.1, 99, 120]]) {
        const room = Quote.roomAreas({ width, length, height }, Quote.FOUR_WALLS);
        const quote = Quote.estimate(room, [part('floor', floorPrice), part('wall', wallPrice, 300, 600, 15)]);
        assert.equal(quote.tileCost, quote.floor.cost + quote.wall.cost);
        assert.equal(quote.subtotal, quote.tileCost + quote.adhesiveCost + quote.groutCost + quote.skirtingCost);
        assert.equal(quote.gst, Math.round(quote.subtotal * 0.18));
        assert.equal(quote.total, quote.subtotal + quote.gst + quote.shipping);
    }
});

test('floor and walls together are the floor quote plus the wall quote', () => {
    const floor = Quote.estimate(KITCHEN, [part('floor', 62)]);
    const wall = Quote.estimate(KITCHEN, [part('wall', 80, 300, 600, 15)]);
    const both = Quote.estimate(KITCHEN, [part('floor', 62), part('wall', 80, 300, 600, 15)]);
    assert.equal(both.boxes, floor.boxes + wall.boxes);
    assert.equal(both.tileCost, floor.tileCost + wall.tileCost);
    assert.equal(wall.netSqft, 434.8);
    assert.equal(wall.skirtingFt, 0, 'skirting goes with the floor only');
    assert.equal(both.skirtingFt, 50);
    assert.equal(both.wastageText, 'Floor +10% · Wall +15%');
});

test('extra for cutting: 15% for layouts with many angled cuts, 10% otherwise and for slabs', () => {
    for (const layout of ['diagonal', 'diagonal_brick', 'herringbone', 'chevron', 'basketweave', 'windmill']) {
        assert.equal(Quote.wastagePct(layout, false), 15, layout);
        assert.equal(Quote.wastagePct(layout, true), 10, `${layout} slab`);
    }
    for (const layout of ['grid', 'brick', 'stack']) assert.equal(Quote.wastagePct(layout, false), 10, layout);
});

test('doors and windows never take more than 60% of a wall', () => {
    const room = Quote.roomAreas({ width: 10, length: 10, height: 10 }, [{ runs_along: 'width', openings_sqft: 500 }]);
    assert.equal(room.openingsSqft, 60);
    assert.equal(room.netWallSqft, 40);
});

test("the customer's own measurement rescales what the photo saw", () => {
    const walls = [{ runs_along: 'width', openings_sqft: 10 }];
    const room = Quote.roomAreas({ width: 10, length: 12, height: 9 }, walls, 1.5, 80);
    assert.equal(room.openingsSqft, 22.5);       // 10 × 1.5²
    assert.equal(room.visibleFloorSqft, 120);    // 80 × 1.5², never more than the whole floor
});

test('areas are rounded to one decimal place', () => {
    const quote = Quote.estimate({ floorSqft: 60.1, netWallSqft: 40.2, skirtingFt: 0 }, [part('floor', 50), part('wall', 50)]);
    assert.equal(quote.netSqft, 100.3);
});

test('a room with no area costs nothing, not even delivery', () => {
    const quote = Quote.estimate({ floorSqft: 0, netWallSqft: 0, skirtingFt: 0 }, [part('floor', 62)]);
    assert.equal(quote.boxes, 0);
    assert.equal(quote.adhesiveBags, 0);
    assert.equal(quote.shipping, 0);
    assert.equal(quote.total, 0);
});
