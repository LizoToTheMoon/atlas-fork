"""Real-world training data for Atlas: real elevation and real land cover, turned into Atlas's
six input layers and ten terrain classes (the same format as the synthetic maps in data.py).

Sources (both free, no account needed):
  * Elevation: Terrain Tiles on AWS Open Data (Mapzen / Tilezen), "terrarium" PNG tiles.
    Mostly NASA SRTM (public domain) on land, with ETOPO1 / GMTED (public domain) for the sea floor
    and high latitudes and a few national datasets in places (see ATTRIBUTION in the output folder).
  * Land cover: ESA WorldCover 2021 v200 (10 m), read from the smaller copies stored inside each
    file (about 300 m a pixel), so only a fraction of each file is downloaded. CC BY 4.0:
    "(c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021)
    processed by ESA WorldCover consortium".

Only numpy and the standard library are used (the PNG and TIFF reading is done here by hand).
"""
import math
import struct
import urllib.error
import urllib.request
import zlib

import numpy as np

from atlas_ai.data import NUM_CLASSES, NUM_INPUT_CHANNELS

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{name}_Map.tif")
USER_AGENT = "atlas-ai-data-fetch/1.0"

ATTRIBUTION = """Real-world training data for Atlas AI
======================================

Elevation: Terrain Tiles (Mapzen / Tilezen, hosted on AWS Open Data).
  Land elevation is mostly NASA SRTM (public domain). The sea floor and some regions use
  ETOPO1 and GMTED2010 (public domain). Some countries use national data with these notices:
  * ArcticDEM terrain data DEM(s) were created from DigitalGlobe, Inc., imagery and funded under
    National Science Foundation awards 1043681, 1559691, and 1542736.
  * Australia: (c) Commonwealth of Australia (Geoscience Australia) 2017.
  * Austria: (c) offene Daten Oesterreichs - Digitales Gelaendemodell (DGM) Oesterreich.
  * Canada: contains information licensed under the Open Government Licence - Canada.
  * Europe: produced using Copernicus data and information funded by the European Union - EU-DEM layers.
  * Mexico: (c) INEGI.
  * New Zealand: data from the New Zealand Land Information Service (LINZ), CC BY 4.0.
  * United Kingdom: contains OS data (c) Crown copyright and database right 2017.
  See https://github.com/tilezen/joerd/blob/master/docs/attribution.md

Land cover: (c) ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021)
  processed by ESA WorldCover consortium. License: CC BY 4.0.
  https://esa-worldcover.org

The terrain classes, elevation scaling, shoreline distance, moisture estimate and river masks
in these files were derived from the above by Atlas AI's fetch_real_data.py.
"""


def fetch(url, byte_range=None, timeout=60, tries=3):
    """Download url (optionally a byte range). Returns bytes, or None if it doesn't exist (404)."""
    headers = {"User-Agent": USER_AGENT}
    if byte_range:
        headers["Range"] = "bytes=%d-%d" % byte_range
    last = None
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as f:
                return f.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
    raise RuntimeError("download failed: %s (%s)" % (url, last))


# ---------------------------------------------------------------- PNG (8-bit RGB / RGBA)

def decode_png(blob):
    """An 8-bit RGB or RGBA PNG, as an array [height, width, channels] of uint8."""
    if blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, width = 8, [], None
    while pos < len(blob):
        length, kind = struct.unpack(">I4s", blob[pos:pos + 8])
        body = blob[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or interlace:
                raise ValueError("unsupported PNG (depth %d, colour %d, interlace %d)" % (depth, color, interlace))
            bpp = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + length
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), dtype=np.uint8)
    stride = width * bpp
    rows = raw.reshape(height, stride + 1)
    out = np.zeros((height, stride), dtype=np.int32)
    prev = np.zeros(stride, dtype=np.int32)
    for r in range(height):
        f, line = rows[r, 0], rows[r, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 2:   # up
            cur = (line + prev) & 255
        elif f == 1:   # sub: each byte adds the one bpp before it (a running sum per channel)
            cur = line.reshape(width, bpp).cumsum(axis=0).reshape(-1) & 255
        else:          # average / paeth: one pixel after another
            cur = np.zeros(stride, dtype=np.int32)
            left = np.zeros(bpp, dtype=np.int32)
            upleft = np.zeros(bpp, dtype=np.int32)
            for i in range(0, stride, bpp):
                up = prev[i:i + bpp]
                if f == 3:
                    v = (line[i:i + bpp] + ((left + up) >> 1)) & 255
                else:
                    p = left + up - upleft
                    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - upleft)
                    pred = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, upleft))
                    v = (line[i:i + bpp] + pred) & 255
                cur[i:i + bpp] = v
                left, upleft = v, up
        out[r] = cur
        prev = cur
    return out.reshape(height, width, bpp).astype(np.uint8)


def terrarium_metres(rgb):
    """Terrarium tiles store height as (R * 256 + G + B / 256) - 32768 metres."""
    rgb = rgb.astype(np.float64)
    return (rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0).astype(np.float32)


# ---------------------------------------------------------------- web-mercator tiles

def mercator_pixel(lat, lon, zoom, tile=256):
    """Global pixel coordinates (x, y) of lat/lon at a zoom level (web mercator)."""
    lat = np.clip(lat, -85.0511, 85.0511)
    n = tile * (2 ** zoom)
    x = (np.asarray(lon) + 180.0) / 360.0 * n
    s = np.sin(np.radians(lat))
    y = (0.5 - np.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


class ElevationTiles:
    """Terrarium tiles at one zoom level, downloaded as needed and kept."""

    def __init__(self, zoom=8, cache=None):
        self.zoom, self.tiles, self.cache = zoom, {}, cache
        self.downloaded = 0

    def tile(self, tx, ty):
        key = (tx, ty)
        if key not in self.tiles:
            n = 2 ** self.zoom
            path = None
            if self.cache is not None:
                path = self.cache / ("terrarium_%d_%d_%d.png" % (self.zoom, tx % n, ty))
            blob = path.read_bytes() if path is not None and path.exists() else None
            if blob is None:
                blob = fetch(TERRARIUM_URL.format(z=self.zoom, x=tx % n, y=ty))
                if blob is None:
                    raise RuntimeError("elevation tile %d/%d/%d is missing" % (self.zoom, tx, ty))
                self.downloaded += len(blob)
                if path is not None:
                    path.write_bytes(blob)
            self.tiles[key] = terrarium_metres(decode_png(blob))
        return self.tiles[key]

    def sample(self, lat, lon):
        """Elevation in metres at arrays of lat/lon (bilinear)."""
        x, y = mercator_pixel(lat, lon, self.zoom)
        x0, y0 = np.floor(x - 0.5).astype(np.int64), np.floor(y - 0.5).astype(np.int64)
        fx, fy = (x - 0.5 - x0).astype(np.float32), (y - 0.5 - y0).astype(np.float32)

        def at(px, py):
            out = np.empty(px.shape, dtype=np.float32)
            tx, ty = px // 256, np.clip(py, 0, 256 * 2 ** self.zoom - 1) // 256
            for key in set(zip(tx.ravel().tolist(), ty.ravel().tolist())):
                m = (tx == key[0]) & (ty == key[1])
                t = self.tile(*key)
                out[m] = t[np.clip(py[m] - key[1] * 256, 0, 255), px[m] - key[0] * 256]
            return out

        a, b = at(x0, y0), at(x0 + 1, y0)
        c, d = at(x0, y0 + 1), at(x0 + 1, y0 + 1)
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


# ---------------------------------------------------------------- WorldCover (cloud-optimized GeoTIFF)

def worldcover_name(lat0, lon0):
    """WorldCover files cover 3 x 3 degrees, named by their south-west corner: N36W120."""
    return "%s%02d%s%03d" % ("N" if lat0 >= 0 else "S", abs(lat0), "E" if lon0 >= 0 else "W", abs(lon0))


def read_worldcover(lat0, lon0, level=5, cache=None):
    """The land cover of the 3 x 3 degree WorldCover file with south-west corner lat0, lon0, from
    one of the smaller copies inside it (level 5: 1125 x 1125, about 300 m a pixel). Rows run
    north to south. Returns (codes uint8, bytes downloaded), or (None, 0) where ESA has no file
    (open ocean)."""
    name = worldcover_name(lat0, lon0)
    path = cache / ("worldcover_%s_L%d.npy" % (name, level)) if cache is not None else None
    if path is not None and path.exists():
        return np.load(path), 0
    url = WORLDCOVER_URL.format(name=name)
    head = fetch(url, (0, 262143))
    if head is None:
        return None, 0
    got = len(head)
    if head[:4] != b"II*\x00":
        raise ValueError("unexpected WorldCover file format (%r)" % head[:4])
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 16: 8}
    offset = struct.unpack("<I", head[4:8])[0]
    ifds = []
    while offset:
        count = struct.unpack("<H", head[offset:offset + 2])[0]
        tags = {}
        for i in range(count):
            e = head[offset + 2 + 12 * i: offset + 14 + 12 * i]
            tag, typ, n = struct.unpack("<HHI", e[:8])
            tags[tag] = (typ, n, e[8:12])
        ifds.append(tags)
        offset = struct.unpack("<I", head[offset + 2 + 12 * count: offset + 6 + 12 * count])[0]

    def values(tags, tag):
        typ, n, inline = tags[tag]
        size = sizes[typ] * n
        if size <= 4:
            blob = inline[:size]
        else:
            at = struct.unpack("<I", inline)[0]
            blob = head[at:at + size] if at + size <= len(head) else fetch(url, (at, at + size - 1))
        fmt = {1: "B", 3: "H", 4: "I", 16: "Q"}[typ]
        return list(struct.unpack("<%d%s" % (n, fmt), blob))

    tags = ifds[min(level, len(ifds) - 1)]
    width, height = values(tags, 256)[0], values(tags, 257)[0]
    tw, th = values(tags, 322)[0], values(tags, 323)[0]
    if values(tags, 259)[0] != 8:
        raise ValueError("WorldCover tiles aren't DEFLATE compressed as expected")
    offsets, counts = values(tags, 324), values(tags, 325)
    across = (width + tw - 1) // tw
    out = np.zeros((height, width), dtype=np.uint8)
    for k, (o, c) in enumerate(zip(offsets, counts)):
        if c == 0:
            continue
        blob = fetch(url, (o, o + c - 1))
        got += len(blob)
        tile = np.frombuffer(zlib.decompress(blob), dtype=np.uint8).reshape(th, tw)
        r, q = (k // across) * th, (k % across) * tw
        h, w = min(th, height - r), min(tw, width - q)
        out[r:r + h, q:q + w] = tile[:h, :w]
    if path is not None:
        np.save(path, out)
    return out, got


# ---------------------------------------------------------------- Atlas's layers and classes

# ESA WorldCover codes: 10 tree cover, 20 shrubland, 30 grassland, 40 cropland, 50 built-up,
# 60 bare / sparse vegetation, 70 snow and ice, 80 permanent water, 90 herbaceous wetland,
# 95 mangroves, 100 moss and lichen, 0 no data (the sea, outside the land files)
VEGETATED = (10, 20, 30, 40, 90, 95, 100)


def grow(mask, steps):
    """A boolean mask grown by `steps` pixels (8-neighbour)."""
    m = mask.copy()
    for _ in range(steps):
        g = m.copy()
        g[1:, :] |= m[:-1, :]
        g[:-1, :] |= m[1:, :]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        g[1:, 1:] |= m[:-1, :-1]
        g[:-1, :-1] |= m[1:, 1:]
        g[1:, :-1] |= m[:-1, 1:]
        g[:-1, 1:] |= m[1:, :-1]
        m = g
    return m


def distance_steps(mask, most):
    """For every pixel, how many grow steps (up to `most`) until `mask` reaches it."""
    d = np.full(mask.shape, most, dtype=np.float32)
    m = mask.copy()
    d[m] = 0
    for k in range(1, most):
        m2 = grow(m, 1)
        d[m2 & ~m] = k
        m = m2
    return d


def blur(a, radius):
    """A box blur, repeated three times (close to a Gaussian), edges clamped."""
    out = a.astype(np.float32)
    for _ in range(3):
        for axis in (0, 1):
            p = np.pad(out, [(radius, radius) if k == axis else (0, 0) for k in range(2)], mode="edge")
            c = np.cumsum(p, axis=axis, dtype=np.float64)
            c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
            n = out.shape[axis]
            hi = np.take(c, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = ((hi - lo) / (2 * radius + 1)).astype(np.float32)
    return out


def to_atlas(elev_m, cover, lat_center):
    """Real elevation (metres, sea floor negative) and WorldCover codes for one square map, as
    Atlas's six input layers [6, H, W] and terrain classes [H, W] (the same as data.make_example).

    Classes: 0 deep ocean, 1 shallow water and lakes, 2 beach, 3 plains, 4 forest, 5 desert,
    6 hills, 7 mountains, 8 snow, 9 river."""
    size = elev_m.shape[0]
    water_code = (cover == 80) | (cover == 0)
    sea = water_code & (elev_m <= 1.0)
    inland_water = water_code & ~sea
    # thin water on land is a river (a few pixels wide), wide water a lake
    narrow = 1 + size // 128
    wide = ~grow(~inland_water, narrow)   # inland water that survives shrinking: lakes
    lake = grow(wide, narrow) & inland_water
    river = inland_water & ~lake
    land = ~sea & ~lake

    elevation = np.clip(elev_m / 5000.0, 0.0, 1.0).astype(np.float32)
    elevation[~land] = 0.0
    # signed distance to the coast (positive inland), like data.py's shoreline layer
    most = max(4, size // 8)
    inland = distance_steps(~land, most)
    seaward = distance_steps(land, most)
    shoreline = np.where(land, inland, -seaward) / most
    shoreline = np.clip(shoreline, -1.0, 1.0).astype(np.float32)
    climate = float(np.clip(1.0 - (abs(lat_center) - 5.0) / 65.0, 0.0, 1.0))
    climate_map = np.full((size, size), climate, dtype=np.float32)
    # moisture: no free rainfall data without an account, so an estimate: how green the land is
    # over a wide area (a third of the map), which follows rainfall closely in most places
    green = np.isin(cover, VEGETATED).astype(np.float32)
    green[~land] = 0.6
    moisture = np.clip(blur(green, max(2, size // 12)), 0.0, 1.0).astype(np.float32)
    guide = np.stack([elevation, land.astype(np.float32), shoreline, climate_map, moisture,
                      river.astype(np.float32)], axis=0)

    labels = np.full((size, size), 3, dtype=np.int64)   # plains: grass, crops, towns, wetland, shrubs
    labels[np.isin(cover, (10, 95)) & land] = 4          # forest (and mangroves)
    labels[(cover == 60) & land & (elev_m < 2500)] = 5   # bare ground: desert
    labels[land & (elev_m >= 1000) & (elev_m < 2200)] = 6
    labels[land & (elev_m >= 2200)] = 7
    labels[np.isin(cover, (10, 95)) & land & (elev_m < 1500)] = 4   # (wooded hills stay forest)
    labels[(cover == 70) & land] = 8                     # snow and ice
    beach = land & (elev_m < 12) & grow(sea, 1) & ~np.isin(cover, (10, 95, 50))
    labels[beach] = 2
    labels[sea & (elev_m < -200)] = 0
    labels[sea & (elev_m >= -200)] = 1
    labels[lake] = 1
    labels[river] = 9
    assert guide.shape[0] == NUM_INPUT_CHANNELS and labels.max() < NUM_CLASSES
    return guide.astype(np.float32), labels


def shrink(guide, labels, size):
    """A [6, S, S] / [S, S] map made smaller to size x size (layers averaged, classes by majority)."""
    s = guide.shape[1]
    k = s // size
    if k <= 1:
        return guide, labels
    g = guide[:, :size * k, :size * k].reshape(guide.shape[0], size, k, size, k).mean(axis=(2, 4))
    blocks = labels[:size * k, :size * k].reshape(size, k, size, k).transpose(0, 2, 1, 3).reshape(size, size, k * k)
    counts = np.stack([(blocks == c).sum(axis=2) for c in range(NUM_CLASSES)], axis=0)
    counts[9] = counts[9] * k   # (rivers are thin: keep them when they cross a block at all)
    return g.astype(np.float32), counts.argmax(axis=0).astype(np.int64)
