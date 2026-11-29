import numpy as np

NUM_CLASSES = 10
NUM_INPUT_CHANNELS = 6
EDGE_FADE_WIDTH = 0.2   # how far in from the map edge land starts to fade (fraction of half the map)
DEFAULT_MAP_SIZE = 2048 # pixels per side for generated worlds (1 m per pixel on a 2 km world)
COAST_WARP = 0.55       # how much island outlines are bent (bays, inlets, peninsulas)
COAST_ROUGHNESS = 0.42  # how ragged coastlines are at every scale
# finer noise layers used only on maps big enough for them: (frequency, weight)
# (each finer layer about half as strong as the last, as in real terrain: rough up close, but not a cliff every
# few metres)
DETAIL_LAYERS = [(32, 0.06), (64, 0.032), (128, 0.016), (256, 0.008)]

TERRAIN_NAMES = [
    "deep_water",
    "shallow_water",
    "beach",
    "plains",
    "forest",
    "desert",
    "hills",
    "mountains",
    "snow",
    "river",
]


def smooth_noise(size, rng):
    """Create inexpensive layered geographical noise with several detail scales."""
    y, x = np.mgrid[0:size, 0:size]
    x = x / max(size - 1, 1)
    y = y / max(size - 1, 1)

    noise = np.zeros((size, size), dtype=np.float32)
    layers = [
        (2, 0.42),
        (4, 0.27),
        (8, 0.18),
        (16, 0.13),
    ]
    # Big maps get finer layers too (ridges, knolls, gullies), or a 2048 map would only be a
    # blurry 128 map. A layer is added only once each of its cells is 8+ pixels wide, and
    # after the original four, so small maps (and the training data) come out exactly as before.
    base_count = len(layers)
    for frequency, weight in DETAIL_LAYERS:
        if frequency * 8 <= size:
            layers.append((frequency, weight))
    for index, (frequency, weight) in enumerate(layers):
        if index < base_count:
            grid = rng.normal(0, 1, (frequency + 1, frequency + 1)).astype(np.float32)
            gx = x * frequency
            gy = y * frequency
            limit = frequency
        else:
            # Fine layers are turned to a random angle: lined up with the map they show a
            # square grid pattern. Turned, the map spans up to 1.42x the layer, so its grid is
            # made bigger and the sample point shifted to stay inside it.
            angle = rng.uniform(0.0, 2.0 * np.pi)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            u = (x - 0.5) * cos_a - (y - 0.5) * sin_a + 0.72
            v = (x - 0.5) * sin_a + (y - 0.5) * cos_a + 0.72
            limit = int(np.ceil(1.44 * frequency)) + 1
            grid = rng.normal(0, 1, (limit + 1, limit + 1)).astype(np.float32)
            gx = u * frequency
            gy = v * frequency

        x0 = np.floor(gx).astype(np.int32)
        y0 = np.floor(gy).astype(np.int32)
        x1 = np.minimum(x0 + 1, limit)
        y1 = np.minimum(y0 + 1, limit)

        tx = gx - x0
        ty = gy - y0
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)

        top = grid[y0, x0] * (1.0 - tx) + grid[y0, x1] * tx
        bottom = grid[y1, x0] * (1.0 - tx) + grid[y1, x1] * tx
        noise += weight * (top * (1.0 - ty) + bottom * ty)

    noise -= float(noise.min())
    noise /= max(float(noise.max()), 1e-6)
    return noise.astype(np.float32)


def widen(mask, radius):
    """Grow a boolean mask by a round brush of this many pixels (0 = unchanged)."""
    if radius <= 0:
        return mask
    grown = mask.copy()
    rows, cols = mask.shape
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr * dr + dc * dc > radius * radius or (dr == 0 and dc == 0):
                continue
            src = mask[max(0, -dr):rows - max(0, dr), max(0, -dc):cols - max(0, dc)]
            grown[max(0, dr):rows - max(0, -dr), max(0, dc):cols - max(0, -dc)] |= src
    return grown


def snow_line_for(climate):
    """Elevation (0..1) above which land is snow: 0.72 on the coldest world, 0.86 on the warmest."""
    return 0.72 + 0.14 * float(climate)


def trace_river(elevation, land, start, max_steps, river_mask):
    """Follow a river downhill from start until it reaches water, the map edge, or another river.

    At each step the river moves to its lowest unvisited neighbour. In a dip with no
    lower neighbour it still moves on (to the lowest unvisited one, even slightly
    uphill), so it spills out of the dip instead of stopping. The old code worked out
    a new direction in that case but never used it, so rivers sat on one cell.
    Returns the list of (row, col) cells the river covers.
    """
    size_r, size_c = elevation.shape
    row, col = start
    visited = set()
    path = []
    for _step in range(max_steps):
        visited.add((row, col))
        path.append((row, col))
        if row <= 1 or row >= size_r - 2 or col <= 1 or col >= size_c - 2:
            break                      # reached the map edge
        if land[row, col] <= 0.5:
            break                      # reached the sea or a lake
        if len(path) > 1 and river_mask[row, col]:
            break                      # joined another river

        best = None
        best_value = None
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = row + dr, col + dc
                if (nr, nc) in visited:
                    continue
                value = elevation[nr, nc] if land[nr, nc] > 0.5 else -1.0   # water pulls rivers in
                if best_value is None or value < best_value:
                    best_value = value
                    best = (nr, nc)
        if best is None:
            break                      # boxed in by its own path
        row, col = best
    return path


def make_example(size, rng, climate=None, landmass=None):
    """Create a coherent synthetic world and explicitly labelled terrain guide."""
    if size < 16 or size % 4:
        raise ValueError("Size must be at least 16 and divisible by 4.")

    climate = float(rng.uniform(0.0, 1.0)) if climate is None else float(climate)
    landmass = float(rng.uniform(0.7, 1.3)) if landmass is None else float(landmass)

    if not 0.0 <= climate <= 1.0:
        raise ValueError("Climate must be between 0 and 1.")
    if not 0.5 <= landmass <= 1.4:
        raise ValueError("Landmass must be between 0.5 and 1.4.")

    y, x = np.mgrid[0:size, 0:size]
    x = (x - size / 2.0) / (size / 2.0)
    y = (y - size / 2.0) / (size / 2.0)

    broad = smooth_noise(size, rng)
    detail = smooth_noise(size, rng)
    moisture_noise = smooth_noise(size, rng)
    # Natural coastlines: every island's outline is bent by smooth noise ("domain warping"),
    # which makes winding coasts, bays, inlets and peninsulas like real archipelagos, and
    # fractal noise roughens it at every scale. (This replaced regular sine waves round
    # each island, which made star shapes.)
    warp_x = (smooth_noise(size, rng) - 0.5) * COAST_WARP
    warp_y = (smooth_noise(size, rng) - 0.5) * COAST_WARP
    coast_noise = smooth_noise(size, rng) - 0.5
    wx, wy = x + warp_x, y + warp_y

    land_shape = np.full((size, size), -10.0, dtype=np.float32)

    # Vary between one broad continent and an island-rich archipelago.
    archipelago = bool(rng.random() < 0.58)
    if archipelago:
        continent_count = int(rng.integers(7, 13))
    else:
        continent_count = int(rng.integers(2, 5))

    for index in range(continent_count):
        if archipelago:
            cx = rng.uniform(-0.86, 0.86)
            cy = rng.uniform(-0.86, 0.86)
            rx = rng.uniform(0.10, 0.30) * landmass
            ry = rng.uniform(0.08, 0.28) * landmass
        else:
            cx = rng.uniform(-0.72, 0.72)
            cy = rng.uniform(-0.72, 0.72)
            rx = rng.uniform(0.28, 0.68) * landmass
            ry = rng.uniform(0.22, 0.56) * landmass

        angle = rng.uniform(0.0, 2.0 * np.pi)
        dx = wx - cx
        dy = wy - cy
        rotated_x = dx * np.cos(angle) + dy * np.sin(angle)
        rotated_y = -dx * np.sin(angle) + dy * np.cos(angle)
        distance = np.sqrt((rotated_x / rx) ** 2 + (rotated_y / ry) ** 2)

        shape = 1.0 - distance
        shape += COAST_ROUGHNESS * coast_noise
        shape += 0.10 * broad
        if index == 0 and not archipelago:
            shape += 0.05
        land_shape = np.maximum(land_shape, shape)

    # Fade land out toward the map border, so islands are whole instead of cut off by
    # the edge of the map. (A shape peaks at about 1.4, so taking 1.6 off at the very
    # edge always leaves open sea there.)
    # The fade follows a rounded, bent outline (not the map's square edge, which gave big islands straight
    # coasts); a thin hard band at the very edge still keeps land off the border.
    round_edge = (np.abs(wx) ** 4 + np.abs(wy) ** 4) ** 0.25
    fade_bent = np.clip(1.0 - (1.0 - round_edge) / EDGE_FADE_WIDTH, 0.0, 1.0)
    border = 1.0 - np.maximum(np.abs(x), np.abs(y))          # 0 at the edge, 1 in the middle
    # (measured from the last pixel: on the far side x only reaches 1 - 2/size)
    fade_edge = np.clip(1.0 - (border - 2.0 / size) / 0.04, 0.0, 1.0)
    fade = np.maximum(fade_bent, fade_edge)
    # (a shape peaks at about 1.75 with the coast noise, so taking 2.2 off at the edge always leaves sea there)
    land_shape = land_shape - 2.2 * fade * fade * (3.0 - 2.0 * fade)

    land = (land_shape > 0.0).astype(np.float32)

    # A broad ridge field provides realistic mountain chains instead of random pixels.
    ridge = 1.0 - np.abs(2.0 * broad - 1.0)
    elevation = (
        0.32 * broad
        + 0.38 * detail
        + 0.30 * ridge
    ).astype(np.float32)
    elevation = np.clip(elevation, 0.0, 1.0)
    # land rises gradually from the shore: low coasts, mountains further inland
    inland = np.clip(land_shape / 0.9, 0.0, 1.0)
    elevation *= 0.12 + 0.88 * inland * inland * (3.0 - 2.0 * inland)
    elevation *= land
    # then stretched back to the full range, so the interiors still reach hills, mountains and snow
    if land.any():
        top = float(np.percentile(elevation[land > 0.5], 99.5))
        if top > 1e-3:
            elevation = np.clip(elevation * (0.92 / top), 0.0, 1.0).astype(np.float32)

    # Lakes are placed only in inland terrain and remove land from those cells.
    lake_mask = np.zeros((size, size), dtype=bool)
    lake_count = int(rng.integers(2, 5))
    for _ in range(lake_count):
        cx = rng.uniform(-0.68, 0.68)
        cy = rng.uniform(-0.68, 0.68)
        radius_x = rng.uniform(0.035, 0.11)
        radius_y = rng.uniform(0.035, 0.11)
        # (bent and roughened like the coasts, so lakes aren't perfect ovals)
        lake = ((wx - cx) / radius_x) ** 2 + ((wy - cy) / radius_y) ** 2 < 1.0 + 2.5 * coast_noise
        lake_mask |= lake
    lake_mask &= land.astype(bool)
    lake_mask &= elevation < 0.72
    land[lake_mask] = 0.0

    shoreline = np.clip(land_shape * 3.0, -1.0, 1.0).astype(np.float32)

    moisture = np.clip(
        0.24
        + 0.52 * moisture_noise
        + 0.24 * broad
        - 0.20 * climate * moisture_noise,
        0.0,
        1.0,
    ).astype(np.float32)

    # Rivers start at high-elevation land and follow the local downhill gradient.
    river_mask = np.zeros((size, size), dtype=bool)
    river_count = int(rng.integers(4, 8))
    for _ in range(river_count):
        candidates = np.argwhere((land > 0.5) & (elevation > 0.52))
        if candidates.size == 0:
            candidates = np.argwhere(land > 0.5)
        if candidates.size == 0:
            continue

        weights = elevation[candidates[:, 0], candidates[:, 1]]
        weights = np.maximum(weights, 0.0)
        probabilities = weights / max(float(weights.sum()), 1e-6)
        start_index = int(rng.choice(len(candidates), p=probabilities))
        start = tuple(map(int, candidates[start_index]))

        for r, c in trace_river(elevation, land, start, size * 2, river_mask):
            river_mask[r, c] = True

    # Rivers are traced one pixel wide: on big maps that's a ditch, so widen them
    # (radius 1 pixel at 512, 4 at 2048; small maps are unchanged)
    river_mask = widen(river_mask, size // 512)

    climate_map = np.full((size, size), climate, dtype=np.float32)
    guide = np.stack([
        elevation,
        land,
        shoreline,
        climate_map,
        moisture,
        river_mask.astype(np.float32),
    ], axis=0).astype(np.float32)

    labels = np.zeros((size, size), dtype=np.int64)

    # Water: a graduated coastal shelf and open ocean.
    labels[(land == 0.0) & (land_shape <= -0.18)] = 0
    labels[(land == 0.0) & (land_shape > -0.18)] = 1

    # Lakes stay in the water domain.
    labels[lake_mask] = 1

    # A thin, normalized coastal strip creates detailed beaches.
    beach = (land > 0.5) & (land_shape >= 0.0) & (land_shape < 0.05) & (elevation < 0.2)
    labels[beach] = 2

    inland_land = (land > 0.5) & (~beach)
    labels[inland_land & (elevation < 0.55)] = 3

    forest = inland_land & (moisture >= 0.46) & (elevation < 0.62)
    labels[forest] = 4

    # desert needs it really dry and warm; moderately dry warm land stays plains/grassland
    # (was moisture < 0.46 and climate > 0.32: every dry spot of any warm world became desert)
    desert = inland_land & (moisture < 0.36 - 0.1 * (1.0 - climate)) & (climate > 0.4) & (elevation < 0.72)
    labels[desert] = 5

    hills = inland_land & (elevation >= 0.60) & (elevation < 0.72)
    labels[hills] = 6

    mountains = inland_land & (elevation >= 0.72) & (elevation < 0.84)
    labels[mountains] = 7

    # Colder worlds have snow lower down the mountains; warmer worlds only on the
    # highest peaks. (Was 0.82 - 0.12 * climate, which put MORE snow on warm worlds.)
    snow_line = snow_line_for(climate)
    snow = inland_land & (elevation >= snow_line)
    labels[snow] = 8

    labels[river_mask & (land > 0.5)] = 9

    return guide, labels


def create_dataset(count=600, size=64, seed=1234):
    """Create a varied synthetic geographical dataset.

    The CLI still requires at least 30 examples; this helper remains usable for
    small tests and downstream integration code.
    """
    if count < 1:
        raise ValueError("Dataset must contain at least 1 example.")

    rng = np.random.default_rng(seed)
    inputs = np.empty((count, NUM_INPUT_CHANNELS, size, size), dtype=np.float32)
    targets = np.empty((count, size, size), dtype=np.int64)

    for index in range(count):
        guide, labels = make_example(size, rng)
        inputs[index] = guide
        targets[index] = labels

    return inputs, targets
