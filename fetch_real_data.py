"""Download real-world terrain for training Atlas: NASA SRTM-based elevation and ESA WorldCover
land cover for about 40 varied regions of the Earth, cut into square maps in Atlas's format.

    python fetch_real_data.py                 # all regions: about 300 maps, about 100 MB downloaded
    python fetch_real_data.py --regions 3     # a quick check (3 regions)
    python train.py --data data/real_maps.npz # train on them

Writes:
    data/real_maps.npz          inputs [N, 6, size, size] and targets [N, size, size], as generate_data.py
    data/real/raw/*.npz         each map at full detail: elevation in metres, WorldCover codes, its bounds
    data/real/places.json       where each map is
    data/real/ATTRIBUTION.txt   the sources and their credit lines (keep it with the data)
Downloads are kept in data/real/cache, so running it again doesn't download them again.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from atlas_ai.realdata import ATTRIBUTION, ElevationTiles, read_worldcover, shrink, to_atlas, worldcover_name

# 3 x 3 degree regions (south-west corner: latitude, longitude), picked for variety: mountains,
# coasts and islands, deserts, rainforest, tundra and ice, plains, fjords, volcanoes, river valleys
REGIONS = [
    (36, -120, "Sierra Nevada and Central Valley, USA"), (45, 6, "the Alps"), (27, 84, "the Himalaya, Nepal"),
    (24, 9, "the Sahara, Algeria"), (-6, -63, "the Amazon"), (60, -150, "Alaska Range"), (63, -21, "Iceland"),
    (-36, 147, "south-east Australia"), (33, 132, "southern Japan"), (18, -72, "Hispaniola"),
    (24, 33, "Egypt and the Red Sea"), (54, -6, "Scotland and Northern Ireland"), (39, 21, "Greece"),
    (-45, 168, "Southern Alps, New Zealand"), (3, 9, "Mount Cameroon and the coast"), (36, 138, "Japanese Alps"),
    (45, -123, "Cascades and Willamette, Oregon"), (36, -114, "Grand Canyon and Utah"), (66, 12, "Norwegian fjords"),
    (-24, 45, "southern Madagascar"), (9, 36, "Ethiopian Highlands"), (-15, -72, "the Andes, Peru"),
    (-27, -69, "Atacama and the Andes"), (42, 72, "Tian Shan, Kyrgyzstan"), (48, 87, "Altai and the steppe"),
    (54, 9, "Denmark"), (6, 99, "Malay Peninsula"), (3, 114, "Borneo"), (-9, 114, "Bali and Lombok"),
    (66, 30, "Kola tundra"), (42, 42, "the Caucasus"), (30, 51, "Zagros Mountains, Iran"),
    (-21, 12, "the Namib coast"), (24, -114, "Baja California"), (48, -126, "Vancouver Island"),
    (9, -84, "Costa Rica"), (15, -93, "Guatemala's volcanoes"), (-3, 36, "Kilimanjaro"),
    (78, 12, "Svalbard"), (60, -45, "southern Greenland"), (36, 117, "Shandong, China"),
    (-33, -72, "central Chile"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=64, help="training map size (Atlas trains at 64)")
    parser.add_argument("--raw-size", type=int, default=128, help="detail each map is cut at (kept in data/real/raw)")
    parser.add_argument("--regions", type=int, default=len(REGIONS), help="how many regions (of %d)" % len(REGIONS))
    parser.add_argument("--out", default="data/real_maps.npz")
    args = parser.parse_args()
    if args.raw_size % args.size:
        raise SystemExit("--raw-size must be a multiple of --size")

    root = Path("data/real")
    cache, raw_dir = root / "cache", root / "raw"
    for d in (cache, raw_dir):
        d.mkdir(parents=True, exist_ok=True)
    (root / "ATTRIBUTION.txt").write_text(ATTRIBUTION, encoding="utf-8")

    elev = ElevationTiles(zoom=8, cache=cache)
    S = args.raw_size
    inputs, targets, places = [], [], []
    downloaded = 0
    started = time.time()
    for n, (lat0, lon0, what) in enumerate(REGIONS[:args.regions]):
        cover, got = read_worldcover(lat0, lon0, cache=cache)
        downloaded += got
        if cover is None:
            print("[%2d/%d] %s: no land-cover file (all sea): skipped" % (n + 1, args.regions, what))
            continue
        made = 0
        for band in range(3):   # three rows of maps, each 1 degree tall (about 111 km)
            south = lat0 + band
            mid = south + 0.5
            width = min(3.0, 1.0 / max(math.cos(math.radians(mid)), 0.05))   # (square on the ground)
            columns = max(1, int(3.0 // width))
            for col in range(columns):
                west = lon0 + (3.0 - columns * width) / 2 + col * width
                lats = south + 1.0 - (np.arange(S) + 0.5) / S
                lons = west + (np.arange(S) + 0.5) / S * width
                LAT, LON = np.meshgrid(lats, lons, indexing="ij")
                rows = np.clip(((lat0 + 3 - LAT) / 3 * cover.shape[0]).astype(int), 0, cover.shape[0] - 1)
                cols = np.clip(((LON - lon0) / 3 * cover.shape[1]).astype(int), 0, cover.shape[1] - 1)
                codes = cover[rows, cols]
                heights = elev.sample(LAT, LON)
                land = (codes != 0) & (codes != 80)
                if land.mean() < 0.03:
                    continue   # (nearly all sea: little to learn from)
                name = "%s_%d_%d" % (worldcover_name(lat0, lon0), band, col)
                np.savez_compressed(raw_dir / (name + ".npz"), elevation_m=np.round(heights).astype(np.int16), worldcover=codes,
                                    south=south, north=south + 1.0, west=west, east=west + width)
                guide, labels = to_atlas(heights, codes, mid)
                guide, labels = shrink(guide, labels, args.size)
                inputs.append(guide)
                targets.append(labels)
                places.append({"name": name, "region": what, "south": south, "north": south + 1.0,
                               "west": round(west, 4), "east": round(west + width, 4)})
                made += 1
        print("[%2d/%d] %s: %d maps  (%.0f MB downloaded so far, %.0f s)" % (
            n + 1, args.regions, what, made, (downloaded + elev.downloaded) / 1e6, time.time() - started))

    if not inputs:
        raise SystemExit("No maps were made.")
    x, y = np.stack(inputs), np.stack(targets)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, inputs=x, targets=y)
    (root / "places.json").write_text(json.dumps(places, indent=1), encoding="utf-8")
    counts = np.bincount(y.ravel(), minlength=10) / y.size * 100
    names = ["deep ocean", "shallow water", "beach", "plains", "forest", "desert", "hills", "mountains", "snow", "river"]
    print("\n%d real maps (%d x %d) in %s; %.0f MB downloaded" % (len(x), args.size, args.size, args.out,
                                                                 (downloaded + elev.downloaded) / 1e6))
    print("terrain:", ", ".join("%s %.1f%%" % (k, v) for k, v in zip(names, counts)))
    print("Credits for the data: data/real/ATTRIBUTION.txt (keep it with the data)")


if __name__ == "__main__":
    main()
