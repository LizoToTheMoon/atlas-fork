# Atlas AI v0.4: natural terrain and satellite colours

Changes to v0.3.2 (below). All tests (numpy only, 18):
`python -m unittest tests.test_fixes tests.test_upgrades tests.test_terrain_look -v`

**Natural coastlines** (`atlas_ai/data.py`)
- Island outlines are bent by smooth noise ("domain warping") and roughened at every scale, giving
  bays, inlets, peninsulas and archipelagos. This replaces the sine waves round each island, which
  made regular star shapes. Judged by eye against real satellite maps (Canadian Arctic, Indonesia,
  Bay of Bengal) used as visual reference only: no map images were used as training data.
- Lakes are bent and roughened the same way (no perfect ovals).
- The edge fade follows a rounded, bent outline, so big islands no longer get straight coasts
  along the map border. Land still never touches the edge (checked over 240 worlds).
- Land rises gradually from the shore (low coasts, mountains inland); heights are then stretched
  back to the full range so interiors still reach hills, mountains and snow.
- Finer detail layers are weaker (each about half the last, like real terrain): no more
  cliff-like bumps every few metres on 2048 maps.
- Beaches are a thin edge; desert needs it really dry and warm (it used to cover every dry spot
  of any warm world, and plains never appeared on warm worlds).

**Satellite colours** (`atlas_ai/colorize.py`, new)
- Every pixel coloured from what's there instead of 10 flat colours: water by depth (turquoise
  shallows to deep navy), plants by moisture and warmth (lush green, olive, dry grass, tundra),
  beach and dune sand, bare rock on steep slopes, snow and glacier ice, hillshading lit from the
  north-west, fine texture, soft blends.
- `generate.py` draws its picture this way by default (`--style classes` for the old flat map).
- Exports now include **`color.png`**, the satellite-style colour map, for game engines.

**Still to do:** rivers run in straight lines down the steepest slope (no meanders); uplands are
mostly bare rock; a 2048 world takes about a minute. The neural model should be retrained (the
terrain labels changed). Learning real terrain needs real data: public elevation (NASA SRTM,
public domain) and land cover (ESA WorldCover, free with credit) are the right sources.

Because the noise, warping and edge changed, a seed gives a different world than in v0.3.2.

---

# Atlas AI v0.3.2: big detailed maps

Changes to v0.3.1 (below). All tests: `python -m unittest tests.test_fixes tests.test_upgrades -v` (numpy only).

- **2048 x 2048 maps by default** (procedural): a 2 km world at 1 metre per pixel, 16x the
  detail of a 512 map. Generating and exporting one takes about 15 s. The neural model still
  defaults to 64 (the size it was trained on).
- **Real fine detail on big maps:** extra noise layers (`DETAIL_LAYERS` in `atlas_ai/data.py`) add
  knolls and gullies; each is turned to a random angle so no square grid pattern shows. They only
  switch on when a map is big enough (each noise cell 8+ pixels), so **maps of 128 pixels or less,
  and the training data, come out exactly as before.**
- **Wider rivers on big maps** (`widen()`): about 9 m across at 2048 instead of a 1-pixel ditch.
- **Islands no longer get cut off by the map edge:** land fades out near the border
  (`EDGE_FADE_WIDTH`). Note this does change maps of every size.
- **`height.r32`** is exported too: the heights in metres as raw little-endian float32, exact and
  easy for game engines to read (no PNG decoder needed). `world.json` describes it.
- `sample_world_2048/` replaces `sample_world_256/`.
- New tests in `tests/test_upgrades.py`: no land on the map edge, small maps unchanged, a 2048 map
  is detailed and has wide rivers, `height.r32` holds the exact heights.

Because of the extra noise layers and the edge fade, a seed gives a different world than in v0.3.1.

---

# Atlas AI v0.3.1: fixes and a data export

Changes to v0.3 (`Atlas_AI_v0_3-master`). Every change is in git, so `git log -p` or
`atlas_v0.3.1_fixes.patch` shows exactly what's different.

## 1. Bug: snow was backwards

`atlas_ai/data.py` had:

```python
snow_line = 0.82 - 0.12 * climate          # climate 0 = cold, 1 = warm
snow = inland_land & (elevation >= max(0.76, snow_line))
```

As the climate gets warmer, the snow line goes *down*, so warm worlds got more snow.
Measured over 8 seeds: **cold worlds had 8 snow cells, warm worlds 179.**

Now `snow_line_for(climate) = 0.72 + 0.14 * climate`: snow starts at 0.72 on the coldest
world and at 0.86 on the warmest (only the highest peaks, or none). Same 8 seeds:
**cold 555 snow cells, warm 0.**

Note: this changes the training labels, so **regenerate the dataset and retrain** before
using `--render-source neural`. An old checkpoint learned the backwards rule.

## 2. Bug: rivers got stuck in dips

When a river reached a cell with no lower neighbour (a dip), the old code worked out a new
direction (`nr`, `nc`) but never used it: it then set `row, col = lowest_row, lowest_col`,
which was the same cell. The river sat there for the rest of its steps.

On a test map with a dip, the old loop took **96 steps but covered only 9 cells**
and never reached the sea.

Now the river logic is its own function, `trace_river()`:
- it moves to the lowest neighbour it hasn't visited yet; in a dip it still moves on
  (to the lowest one, even slightly uphill), so it spills out like real water
- water cells count as lowest, so rivers head into the sea or a lake when one is next to them
- it stops at the sea/lake, at the map edge, or when it joins another river

Because the old code drew random numbers in the stuck case, the same `--seed` now gives
slightly different rivers than v0.3.

## 3. New: export the world as data (`--export`)

`generate.py` only saved a picture (with a title and margins), which a game can't load.
Now:

```powershell
python generate.py --render-source procedural --seed 42 --size 256 --export worlds/island42
```

writes a folder:

| File | What it is |
|---|---|
| `height.png` | 16-bit grayscale heightmap: land and sea floor |
| `terrain.png` | 8-bit terrain class per cell (0..9, same order as `TERRAIN_NAMES`) |
| `water.png` | 255 where there's standing water (sea and lakes), 0 elsewhere |
| `world.json` | scale, sea level, and how to turn pixels into metres |

`metres = height_min_m + value / 65535 * (height_max_m - height_min_m)`, sea level is 0 m.
Options: `--world-size` (metres across, default 2048), `--height-m` (highest peak, default 400),
`--depth-m` (deepest sea, default 60). Row 0 is the north edge, column 0 the west edge.

The code is in `atlas_ai/export.py`. It writes PNGs with just numpy and the standard
library: no new requirements.

`sample_world_256/` is an example export (seed 42, 256x256), with a `preview.png`.

## 4. Smaller things

- `generate.py` only imports PyTorch when it needs the neural model, so
  `--render-source procedural` (and `--export` with it) works without PyTorch installed.
- Maps of any size divisible by 4 work: 256x256 generates and exports in about 0.1 s.

## Tests

`tests/test_fixes.py` checks all of the above and needs only numpy:

```powershell
python -m unittest tests.test_fixes -v
```

6 tests: the snow line rises with climate; cold worlds get more snow than warm ones; a
river spills out of a dip and reaches the sea; generated worlds still get rivers; 8- and
16-bit PNGs read back exactly; an exported world decodes back to the right heights, terrain
and water. The original `tests/test_pipeline.py` is unchanged (it needs PyTorch).

## Suggestions (not changed)

- **The neural network learns rules the code already has.** The labels come from
  if-statements on the inputs (`elevation >= 0.72` means mountains, and so on), so the network
  can only learn to copy those thresholds. Training it on real elevation and land-cover data
  (e.g. public satellite datasets) would let it learn things the rules can't.
- **Islands get cut off at the map edge.** Continent centres can be placed up to 0.86 from
  the middle, with radii that reach past the edge. Fading `land_shape` down near the
  border would keep worlds whole.
- **The README describes v0.4** (and `models/atlas_v03_backup.pt`), but this download is v0.3
  with no models folder.
