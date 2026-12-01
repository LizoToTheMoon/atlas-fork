"""Satellite-style colours for a generated world: what it would look like from space.

Instead of one flat colour per terrain class, every pixel is coloured from what's there:
  - water by depth: turquoise shallows, blue shelf, deep navy ocean; darker lakes
  - plants by moisture and warmth: lush dark green, olive, dry grass, brown tundra
  - beach sand, desert sand with dunes, bare rock on steep slopes, snow and ice on cold peaks
  - hillshading (lit from the north-west, as satellite maps are), fine texture, soft blends

    from atlas_ai.colorize import satellite_colors
    rgb = satellite_colors(guide, labels, heights_m, metres_per_pixel=1.0, seed=42)   # uint8 [H, W, 3]
"""
import numpy as np

from atlas_ai.data import smooth_noise

# sRGB colours sampled to match real satellite imagery
DEEP_OCEAN = (9, 30, 74)
OCEAN = (16, 58, 120)
SHELF = (34, 108, 165)
SHALLOWS = (68, 166, 178)
LAKE = (24, 58, 92)
RIVER = (38, 92, 128)
BEACH = (206, 190, 146)
LUSH = (34, 66, 30)          # tropical forest
FOREST = (52, 82, 40)        # temperate forest
GREEN = (84, 106, 56)        # meadow
OLIVE = (118, 120, 72)
DRY_GRASS = (156, 144, 96)
DESERT = (204, 176, 126)
DUNE_LIGHT = (222, 198, 150)
TUNDRA = (110, 102, 82)
COLD_FOREST = (56, 70, 52)
ROCK = (122, 116, 108)
DARK_ROCK = (88, 84, 80)
SNOW = (238, 242, 246)
GLACIER = (206, 222, 234)

# terrain classes (atlas_ai.data.TERRAIN_NAMES)
DEEP, SHALLOW, SAND, PLAINS, FORESTS, DESERTS, HILLS, MOUNTAINS, SNOWS, RIVERS = range(10)


def _c(rgb):
    return np.array(rgb, dtype=np.float32)


def _mix(a, b, t):
    t = np.asarray(t, dtype=np.float32)[..., None]
    return a + (b - a) * t


def _box_blur(img, radius):
    """Blur an [H, W, C] image by a square of radius pixels (separable running sums)."""
    if radius <= 0:
        return img
    out = img.astype(np.float32)
    for axis in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[axis] = (radius + 1, radius)
        c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
        hi = np.take(c, np.arange(2 * radius + 1, c.shape[axis]), axis=axis)
        lo = np.take(c, np.arange(0, c.shape[axis] - 2 * radius - 1), axis=axis)
        out = (hi - lo) / (2 * radius + 1)
    return out


def satellite_colors(guide, labels, heights_m, metres_per_pixel=1.0, seed=0):
    """Colour a world like a satellite photo. Returns uint8 [H, W, 3]."""
    size = labels.shape[0]
    rng = np.random.default_rng(seed + 7919)   # (its own numbers: the world itself isn't changed)
    elevation, land, shoreline = guide[0], guide[1] > 0.5, guide[2]
    climate = float(guide[3].flat[0])
    moisture = guide[4]
    h = heights_m.astype(np.float32)

    texture = smooth_noise(size, rng) - 0.5       # big patches (fields, groves, scree)
    fine = smooth_noise(size, rng) - 0.5
    speckle = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)

    # ---- water: colour by depth (the sea) or dark (lakes)
    depth = np.maximum(-h, 0.0)
    water = _mix(_c(SHALLOWS), _c(SHELF), np.clip(depth / 6.0, 0, 1))
    water = _mix(water, _c(OCEAN), np.clip((depth - 6.0) / 18.0, 0, 1))
    water = _mix(water, _c(DEEP_OCEAN), np.clip((depth - 24.0) / 30.0, 0, 1))
    lake = (~land) & (shoreline > 0.0)
    water[lake] = _c(LAKE)

    # ---- land: plants follow moisture and warmth (colder higher up)
    warmth = np.clip(climate - 0.6 * elevation + 0.1 * texture, 0.0, 1.0)
    wet = np.clip(moisture + 0.25 * texture, 0.0, 1.0)
    warm_veg = _mix(_c(DRY_GRASS), _c(OLIVE), np.clip(wet * 2.0, 0, 1))
    warm_veg = _mix(warm_veg, _c(GREEN), np.clip(wet * 2.0 - 0.6, 0, 1))
    forest = _mix(_c(FOREST), _c(LUSH), np.clip((warmth - 0.45) * 2.5, 0, 1))
    cold_veg = _mix(_c(TUNDRA), _c(COLD_FOREST), np.clip(wet - 0.4, 0, 1) * 1.6)
    veg = _mix(cold_veg, warm_veg, np.clip((warmth - 0.18) / 0.25, 0, 1))
    is_forest = labels == FORESTS
    veg[is_forest] = _mix(_mix(cold_veg, forest, np.clip((warmth - 0.12) / 0.2, 0, 1)), _c(LUSH), 0.0)[is_forest]

    colour = veg
    sand = labels == SAND
    colour[sand] = _c(BEACH)
    desert = labels == DESERTS
    dunes = np.clip(0.5 + 1.4 * fine, 0, 1)
    colour[desert] = _mix(_c(DESERT), _c(DUNE_LIGHT), dunes)[desert]
    hills = labels == HILLS
    colour[hills] = _mix(colour, _c(ROCK), 0.22)[hills]
    mountains = labels == MOUNTAINS
    colour[mountains] = _mix(_c(ROCK), _c(DARK_ROCK), np.clip(0.5 + texture, 0, 1))[mountains]

    # bare rock wherever it's too steep for plants (cliffs, gorges): judged on the slope over ~6 m, not pixel to
    # pixel (a bump isn't a cliff)
    gy, gx = np.gradient(h, metres_per_pixel)
    sm = _box_blur(h[..., None], max(1, int(round(3.0 / metres_per_pixel))))[..., 0]
    sgy, sgx = np.gradient(sm, metres_per_pixel)
    slope = np.sqrt(sgx * sgx + sgy * sgy)
    cliff = np.clip((slope - 0.8) / 0.6, 0, 1) * land
    colour = _mix(colour, _mix(_c(ROCK), _c(DARK_ROCK), np.clip(0.5 + fine, 0, 1)), cliff)

    # snow and ice: the snow class, softened at its edge, thinner on steep faces
    snow = (labels == SNOWS).astype(np.float32)
    snow = np.clip(_box_blur(snow[..., None], max(1, size // 256))[..., 0] * 1.4 - 0.2, 0, 1) * land
    snow *= 1.0 - 0.7 * cliff
    colour = _mix(colour, _mix(_c(GLACIER), _c(SNOW), np.clip(0.5 + 2.0 * fine, 0, 1)), snow)

    rivers = (labels == RIVERS) & land
    colour[rivers] = _c(RIVER)

    # soft blends between areas (not pixel-hard edges), on land only
    colour = np.where(land[..., None], _box_blur(colour, max(1, size // 1024)), colour)

    # ---- texture: patchy and grainy like the real thing
    vary = 1.0 + 0.10 * texture + 0.05 * fine + 0.025 * speckle
    colour = colour * np.where(land, vary, 1.0 + 0.02 * fine)[..., None]

    # ---- put land and water together, with a soft wet edge along the shore
    shore = np.clip(1.0 - np.abs(h) / 1.5, 0, 1)
    out = np.where(land[..., None], colour, water)
    out = _mix(out, _mix(out, _c(SHALLOWS), 0.35), shore * (~land))

    # ---- hillshade: sunlight from the north-west, a little steeper than real so relief shows
    k = 1.2
    nx, ny, nz = -(0.5 * gx + 0.5 * sgx) * k, -(0.5 * gy + 0.5 * sgy) * k, np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    sun = np.array([-0.55, -0.55, 0.63], dtype=np.float32)          # (west, north, up)
    light = (nx * sun[0] + ny * sun[1] + nz * sun[2]) * inv
    shade = np.clip(0.5 + 0.7 * light, 0.45, 1.25)
    out = out * np.where(land, shade, 1.0)[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)
