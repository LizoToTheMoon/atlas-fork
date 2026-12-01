"""Save a generated world as raw data a game engine can load (not just a picture).

A world folder holds:
    height.png     16-bit grayscale heightmap (land and sea floor)
    height.r32     the same heights in metres, raw little-endian float32 (exact; easy for engines)
    color.png      what the world looks like from space (satellite-style colours, hillshaded)
    terrain.png    8-bit terrain class per cell (0..9, see TERRAIN_NAMES)
    water.png      8-bit mask: 255 where there is standing water (sea and lakes)
    world.json     scale, sea level and how to turn pixel values into metres

Turning a height.png pixel into metres:
    metres = height_min_m + value / 65535 * (height_max_m - height_min_m)
Sea level is at 0 m. One pixel is world_size_m / width metres across.
Row 0 of every image is the world's north edge (-Z in a Y-up engine); column 0 is its west edge.

The PNG writer below only needs numpy and the standard library.
"""
import json
import struct
import zlib
from pathlib import Path

import numpy as np

from atlas_ai.data import TERRAIN_NAMES

FORMAT_VERSION = 1


def _png_chunk(kind, data):
    chunk = kind + data
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)


def write_gray_png(path, image):
    """Write a 2D uint8 or uint16 array as a grayscale PNG."""
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("Expected a 2D image.")
    if image.dtype == np.uint8:
        bit_depth, raw_rows = 8, image
    elif image.dtype == np.uint16:
        bit_depth, raw_rows = 16, image.astype(">u2")   # PNG stores 16-bit values big-endian
    else:
        raise ValueError("Image must be uint8 or uint16.")
    height, width = image.shape
    rows = raw_rows.reshape(height, -1).view(np.uint8).reshape(height, -1)
    raw = np.hstack([np.zeros((height, 1), dtype=np.uint8), rows]).tobytes()   # filter byte 0 on each row
    header = struct.pack(">IIBBBBB", width, height, bit_depth, 0, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header) + _png_chunk(b"IDAT", zlib.compress(raw, 9)) + _png_chunk(b"IEND", b"")
    Path(path).write_bytes(data)


def write_rgb_png(path, image):
    """Write an [H, W, 3] uint8 array as a colour PNG."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an [H, W, 3] image.")
    height, width, _ = image.shape
    raw = np.hstack([np.zeros((height, 1), dtype=np.uint8), image.reshape(height, -1)]).tobytes()
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header) + _png_chunk(b"IDAT", zlib.compress(raw, 6))
                           + _png_chunk(b"IEND", b""))


def read_gray_png(path):
    """Read back a PNG written by write_gray_png (for tests and tools)."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG file.")
    pos, idat, width = 8, b"", None
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack(">IIBB", body[:10])
            if color_type != 0:
                raise ValueError("Only grayscale PNGs are supported.")
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    bytes_per_px = bit_depth // 8
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height, 1 + width * bytes_per_px)
    if np.any(rows[:, 0] != 0):
        raise ValueError("Only unfiltered PNG rows are supported.")
    pixels = rows[:, 1:].copy()
    if bit_depth == 16:
        return pixels.view(">u2").astype(np.uint16).reshape(height, width)
    return pixels.reshape(height, width)


def world_heights(guide, height_m=400.0, depth_m=60.0):
    """Turn a guide (from make_example) into heights in metres, with sea level at 0.

    Land rises from 0 to height_m with elevation. The sea floor deepens away from the
    coast, down to depth_m. Lakes sit a little below the land around them (their
    elevation is kept from before the lake was cut out), so they don't become pits.
    """
    elevation, land, shoreline = guide[0], guide[1], guide[2]
    heights = np.empty(elevation.shape, dtype=np.float64)
    is_land = land > 0.5
    lake = (~is_land) & (shoreline > 0.0)
    sea = (~is_land) & (~lake)
    # land: never exactly at sea level, so coasts don't flood
    heights[is_land] = 0.5 + elevation[is_land] * (height_m - 0.5)
    heights[lake] = np.maximum(elevation[lake] * height_m - 2.0, -2.0)
    heights[sea] = -(1.0 + np.clip(-shoreline[sea], 0.0, 1.0) * (depth_m - 1.0))
    return heights


def export_world(folder, guide, terrain, seed, climate, landmass, source,
                 world_size_m=2048.0, height_m=400.0, depth_m=60.0, seed_text=None):
    """Write height.png, terrain.png, water.png and world.json into folder. Returns the folder path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    terrain = np.asarray(terrain)
    if terrain.shape != guide.shape[1:]:
        raise ValueError("Terrain map and guide must be the same size.")

    heights = world_heights(guide, height_m, depth_m)
    low, high = -float(depth_m), float(height_m)
    scaled = np.round((heights - low) / (high - low) * 65535.0)
    write_gray_png(folder / "height.png", np.clip(scaled, 0, 65535).astype(np.uint16))
    # the same heights in metres as raw 32-bit floats (little-endian, row by row): exact, and
    # trivial for an engine to read without a PNG decoder
    heights.astype("<f4").tofile(folder / "height.r32")
    write_gray_png(folder / "terrain.png", terrain.astype(np.uint8))
    water = (guide[1] <= 0.5)
    write_gray_png(folder / "water.png", np.where(water, 255, 0).astype(np.uint8))
    size = int(terrain.shape[0])
    # what it looks like from space: a colour map an engine can lay on the ground
    from atlas_ai.colorize import satellite_colors
    write_rgb_png(folder / "color.png", satellite_colors(guide, terrain, heights, float(world_size_m) / size, int(seed)))
    info = {
        "format": "atlas-world",
        "format_version": FORMAT_VERSION,
        "width": size,
        "height": size,
        "world_size_m": float(world_size_m),
        "metres_per_pixel": float(world_size_m) / size,
        "height_min_m": low,
        "height_max_m": high,
        "sea_level_m": 0.0,
        "height_encoding": "metres = height_min_m + value / 65535 * (height_max_m - height_min_m)",
        "height_raw": "height.r32: width*height little-endian float32 metres, row by row",
        "orientation": "row 0 = north edge (-Z), column 0 = west edge (-X)",
        "terrain_classes": {str(i): name for i, name in enumerate(TERRAIN_NAMES)},
        "seed": int(seed),
        "seed_string": str(int(seed)),   # (exact even where JSON numbers are 53-bit, e.g. JavaScript)
        "seed_text": None if seed_text is None else str(seed_text),
        "climate": float(climate),
        "landmass": float(landmass),
        "source": source,
    }
    (folder / "world.json").write_text(json.dumps(info, indent=2))
    return folder
