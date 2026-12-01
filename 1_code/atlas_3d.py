"""Turn an Atlas world into a realistic 3D model with textures.

    python atlas_3d.py worlds/seed_152                  # -> worlds/seed_152/3d/
    python atlas_3d.py worlds/seed_152 --drops 400000 --step 2

What it does:
  1. coasts: land eases down to a beach instead of a cliff, the sea floor shelves away gently
  2. erosion: rain drops run downhill carrying soil, carving gullies and valleys and filling basins
     (Hans Theobald Beyer's 2015 droplet method; here thousands of drops run side by side in numpy)
  3. textures, worked out per pixel from the terrain classes, slope and height:
     grass, forest, dirt, sand, wet sand at the waterline, rock on steep ground, snow up high
       albedo.png     colour
       normal.png     full-detail surface normals (the mesh can be lighter and still look sharp)
       roughness.png
  4. terrain.obj + terrain.mtl (the mesh, uv-mapped to the textures) and sea.obj (a flat sea plane)

Open terrain.obj in Blender (File > Import > Wavefront .obj): the textures come with it.
Only numpy is needed.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from atlas_ai.export import read_gray_png, write_gray_png, write_rgb_png


# ---------------------------------------------------------------- loading

def load_world(folder: Path):
    info = json.loads((folder / "world.json").read_text())
    w, h = int(info["width"]), int(info["height"])
    heights = np.fromfile(folder / "height.r32", dtype="<f4", count=w * h).reshape(h, w).astype(np.float32)
    classes = None
    tp = folder / "terrain.png"
    if tp.exists():
        classes = np.clip(read_gray_png(tp).astype(np.int32), 0, 9)
        if classes.shape != heights.shape:
            classes = None
    return info, heights, classes


# ---------------------------------------------------------------- helpers

def shift(a, dy, dx, fill):
    out = np.full_like(a, fill)
    h, w = a.shape
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[ys, xs] = a[yd, xd]
    return out


def distance_to(mask_inside, limit):
    """Rough distance (cells) from each inside cell to the nearest outside one, up to `limit`."""
    d = np.where(mask_inside, np.float32(limit), np.float32(0))
    steps = [(0, 1, 1.0), (0, -1, 1.0), (1, 0, 1.0), (-1, 0, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    for _ in range(int(limit) + 1):
        new = d
        for dy, dx, c in steps:
            new = np.minimum(new, shift(d, dy, dx, limit) + c)
        if np.array_equal(new, d):
            break
        d = new
    return d


def blur(a, passes=1):
    for _ in range(passes):
        a = (a * 4 + shift(a, 0, 1, 0) + shift(a, 0, -1, 0) + shift(a, 1, 0, 0) + shift(a, -1, 0, 0)) / 8
        # (edges: the shifts bring in zeros; put the border back)
    return a


def value_noise(shape, cells, rng):
    """Smooth random field, `cells` lattice cells across."""
    h, w = shape
    g = rng.random((cells + 2, cells + 2)).astype(np.float32)
    y = np.linspace(0, cells, h, dtype=np.float32)
    x = np.linspace(0, cells, w, dtype=np.float32)
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = y - iy, x - ix
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[iy][:, ix]; b = g[iy][:, ix + 1]; c = g[iy + 1][:, ix]; d = g[iy + 1][:, ix + 1]
    fx, fy = fx[None, :], fy[:, None]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(shape, cells, octaves, rng):
    s, amp, norm = 0, 0.5, 0
    for o in range(octaves):
        s = s + amp * value_noise(shape, cells << o, rng)
        norm += amp
        amp *= 0.5
    return s / norm


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- 1. coasts

def shape_coasts(hm, sea, mpp, ramp_m=160.0):
    land = hm > sea
    ramp = max(ramp_m / mpp, 1.0)
    to_sea = distance_to(land, ramp)
    to_land = distance_to(~land, 120.0)
    t = np.minimum(to_sea / ramp, 1)
    t = t * t * (3 - 2 * t)
    up = sea + 0.4 + (hm - sea - 0.4) * (0.03 + 0.97 * t)
    down = np.maximum(hm, sea - 0.3 - to_land * mpp * 0.06)
    return np.where(land, up, down).astype(np.float32)


# ---------------------------------------------------------------- 2. erosion

def erode(hm, sea, drops, seed=1, batch=20000, verbose=True):
    H, W = hm.shape
    m = hm.ravel().copy()
    rng = np.random.default_rng(seed)
    inertia, cap_k, min_cap, erode_k, dep_k, evap, grav, steps = 0.05, 4.0, 0.01, 0.3, 0.3, 0.015, 4.0, 80

    def sample(px, pz):
        ix, iz = px.astype(np.int64), pz.astype(np.int64)
        fx, fz = px - ix, pz - iz
        i = iz * W + ix
        a, b, c, d = m[i], m[i + 1], m[i + W], m[i + W + 1]
        gx = (b - a) * (1 - fz) + (d - c) * fz
        gz = (c - a) * (1 - fx) + (d - b) * fx
        h = a * (1 - fx) * (1 - fz) + b * fx * (1 - fz) + c * (1 - fx) * fz + d * fx * fz
        return h, gx, gz, i, fx, fz

    def spread(i, fx, fz, amount):
        np.add.at(m, i, amount * (1 - fx) * (1 - fz))
        np.add.at(m, i + 1, amount * fx * (1 - fz))
        np.add.at(m, i + W, amount * (1 - fx) * fz)
        np.add.at(m, i + W + 1, amount * fx * fz)

    done = 0
    while done < drops:
        n = min(batch, drops - done)
        done += n
        px = (2 + rng.random(n) * (W - 5)).astype(np.float32)
        pz = (2 + rng.random(n) * (H - 5)).astype(np.float32)
        alive = m[pz.astype(np.int64) * W + px.astype(np.int64)] > sea + 0.5
        px, pz = px[alive], pz[alive]
        k = len(px)
        dx = np.zeros(k, np.float32); dz = np.zeros(k, np.float32)
        speed = np.ones(k, np.float32); water = np.ones(k, np.float32); sed = np.zeros(k, np.float32)
        for _ in range(steps):
            if len(px) == 0:
                break
            h, gx, gz, i, fx, fz = sample(px, pz)
            dx = dx * inertia - gx * (1 - inertia)
            dz = dz * inertia - gz * (1 - inertia)
            ln = np.sqrt(dx * dx + dz * dz)
            keep = ln > 1e-6
            ln = np.where(keep, ln, 1)
            dx, dz = dx / ln, dz / ln
            npx, npz = px + dx, pz + dz
            keep &= (npx >= 2) & (npz >= 2) & (npx < W - 3) & (npz < H - 3)
            if not keep.any():
                break
            # (drops that stopped: leave what they carry where they are)
            gone = ~keep
            if gone.any():
                spread(i[gone], fx[gone], fz[gone], sed[gone])
            sel = keep
            px, pz, dx, dz, speed, water, sed = npx[sel], npz[sel], dx[sel], dz[sel], speed[sel], water[sel], sed[sel]
            h, i, fx, fz = h[sel], i[sel], fx[sel], fz[sel]
            nh = sample(px, pz)[0]
            dh = nh - h
            cap = np.maximum(-dh * speed * water * cap_k, min_cap)
            depositing = (sed > cap) | (dh > 0)
            drop = np.where(dh > 0, np.minimum(dh, sed), (sed - cap) * dep_k)
            drop = np.where(depositing, drop, 0)
            take = np.where(depositing, 0, np.minimum((cap - sed) * erode_k, -dh))
            # (never dig below the sea floor round the coast)
            take = np.minimum(take, np.maximum(h - sea + 1.0, 0))
            spread(i, fx, fz, drop - take)
            sed = sed - drop + take
            speed = np.sqrt(np.maximum(speed * speed + dh * -grav, 0))
            water = water * (1 - evap)
            on = nh > sea
            if not on.all():
                spread(i[~on], fx[~on], fz[~on], sed[~on] * 0.5)
                px, pz, dx, dz, speed, water, sed = px[on], pz[on], dx[on], dz[on], speed[on], water[on], sed[on]
        if verbose:
            print(f"  erosion: {done}/{drops} drops", end="\r")
    if verbose:
        print()
    out = m.reshape(H, W)
    # (a light smoothing: the bilinear brush leaves faint speckle)
    sm = blur(out, 1)
    sm[0, :], sm[-1, :], sm[:, 0], sm[:, -1] = out[0, :], out[-1, :], out[:, 0], out[:, -1]
    return sm.astype(np.float32)


# ---------------------------------------------------------------- 3. textures

VEG = np.array([0, 0, 0, 0.55, 1.0, 0.05, 0.3, 0.05, 0, 0.25], np.float32)
SAND = np.array([0.5, 0.6, 1.0, 0, 0, 0.85, 0, 0, 0, 0.3], np.float32)


def normals(hm, mpp):
    gx = (shift(hm, 0, -1, 0) - shift(hm, 0, 1, 0)) / (2 * mpp)
    gz = (shift(hm, -1, 0, 0) - shift(hm, 1, 0, 0)) / (2 * mpp)
    gx[:, 0] = gx[:, 1]; gx[:, -1] = gx[:, -2]; gz[0, :] = gz[1, :]; gz[-1, :] = gz[-2, :]
    n = np.stack([-gx, np.ones_like(hm), -gz], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def textures(hm, classes, sea, mpp, seed=1, noise=None):
    """noise: optional (big, metre, fine) fields 0..1 the size of hm (the infinite generator passes world-space ones)."""
    rng = np.random.default_rng(seed + 99)
    shape = hm.shape
    if classes is None:
        veg = np.full(shape, 0.5, np.float32); sand = np.zeros(shape, np.float32); snow = np.zeros(shape, np.float32)
    else:
        veg, sand, snow = VEG[classes], SAND[classes], (classes == 8).astype(np.float32)
        veg, sand, snow = blur(veg, 3), blur(sand, 3), blur(snow, 3)
    size_m = shape[1] * mpp
    if noise is not None:
        n1, n2, n3 = noise
    else:
        n1 = fbm(shape, max(2, int(size_m / 12.5 / 16)), 4, rng)   # (big patches)
        n2 = fbm(shape, max(4, int(size_m / 1.1 / 16)), 3, rng)    # (metre-scale)
        n3 = rng.random(shape).astype(np.float32) * 0.5 + 0.5 * blur(rng.random(shape).astype(np.float32), 1)
    N = normals(hm, mpp)
    steep = 1 - N[..., 1]
    h = hm - sea
    col = lambda r, g, b: np.array([r, g, b], np.float32)
    E = lambda a: a[..., None]
    grass = mix(col(0.30, 0.36, 0.16), col(0.42, 0.44, 0.22), E(n1)) * E(0.85 + 0.3 * n3)
    forest = mix(col(0.13, 0.20, 0.09), col(0.20, 0.26, 0.12), E(n2)) * E(0.8 + 0.4 * n3)
    dirt = mix(col(0.36, 0.30, 0.22), col(0.46, 0.40, 0.30), E(n2))
    rock = mix(col(0.36, 0.34, 0.32), col(0.52, 0.50, 0.46), E(n2)) * E(0.8 + 0.4 * n3)
    sandc = mix(col(0.70, 0.62, 0.46), col(0.80, 0.74, 0.58), E(n3))
    c = mix(dirt, grass, E(np.clip(veg * 1.6, 0, 1)))
    c = mix(c, forest, E(np.clip(veg * 2 - 1, 0, 1)))
    c = mix(c, sandc, E(sand))
    rough = np.full(shape, 0.9, np.float32)
    # gullies the rain cut: darker, damper soil
    curv = blur(hm, 2) - hm
    c = c * E(1 - np.clip(curv * 0.6, 0, 0.25))
    rocky = smoothstep(0.28, 0.5, steep + n2 * 0.12 + np.clip(h / 400, 0, 1) * 0.15)
    c = mix(c, rock, E(rocky))
    wet = 1 - smoothstep(0.3, 1.6, h)
    c = mix(c, c * 0.55, E(wet))
    rough = mix(rough, 0.35, wet)
    under = h < 0
    c[under] = mix(sandc * 0.8, col(0.18, 0.22, 0.18), E(np.clip(-h / 20, 0, 1)))[under]
    s = np.clip(snow + smoothstep(240, 300, h + n1 * 30), 0, 1) * (1 - smoothstep(0.35, 0.6, steep))
    c = mix(c, col(0.92, 0.94, 0.97), E(s))
    rough = mix(rough, 0.55, s)
    albedo = np.clip(c, 0, 1)   # (already sRGB-ish display values, like a photo texture)
    # the normal map in the texture's own frame (tangent space of a flat ground: x east, y north, z up)
    nm = np.stack([N[..., 0], -N[..., 2], N[..., 1]], -1) * 0.5 + 0.5
    return albedo, nm, rough


# ---------------------------------------------------------------- 4. mesh

def write_obj(path, hm, mpp, step, mtl_name):
    H, W = hm.shape
    xs = np.arange(0, W, step); zs = np.arange(0, H, step)
    if xs[-1] != W - 1: xs = np.append(xs, W - 1)
    if zs[-1] != H - 1: zs = np.append(zs, H - 1)
    nx, nz = len(xs), len(zs)
    sub = hm[np.ix_(zs, xs)]
    N = normals(hm, mpp)[np.ix_(zs, xs)]
    X, Z = np.meshgrid((xs - (W - 1) / 2) * mpp, (zs - (H - 1) / 2) * mpp)
    U, V = np.meshgrid(xs / (W - 1), 1 - zs / (H - 1))
    idx = np.arange(nx * nz).reshape(nz, nx) + 1
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    with open(path, "w", newline="\n") as f:
        f.write(f"# Atlas world, made by atlas_3d.py\nmtllib {mtl_name}.mtl\no terrain\n")
        f.write("\n".join(f"v {x:.2f} {y:.3f} {z:.2f}" for x, y, z in zip(X.ravel(), sub.ravel(), Z.ravel())) + "\n")
        f.write("\n".join(f"vt {u:.5f} {v:.5f}" for u, v in zip(U.ravel(), V.ravel())) + "\n")
        f.write("\n".join(f"vn {p:.4f} {q:.4f} {r:.4f}" for p, q, r in N.reshape(-1, 3)) + "\n")
        f.write(f"usemtl {mtl_name}\ns 1\n")
        f.write("\n".join(f"f {p}/{p}/{p} {r}/{r}/{r} {q}/{q}/{q}\nf {q}/{q}/{q} {r}/{r}/{r} {s}/{s}/{s}"
                          for p, q, r, s in zip(a, b, c, d)) + "\n")
    return nx * nz, 2 * len(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("world", help="an Atlas world folder (has world.json, height.r32, terrain.png)")
    ap.add_argument("--out", help="output folder (default: <world>/3d)")
    ap.add_argument("--drops", type=int, default=300000, help="rain drops of erosion (0: none)")
    ap.add_argument("--step", type=int, default=4, help="mesh detail: 1 every cell (huge), 2, 4 (default), 8")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    folder = Path(args.world)
    out = Path(args.out) if args.out else folder / "3d"
    out.mkdir(parents=True, exist_ok=True)
    info, hm, classes = load_world(folder)
    sea, mpp = float(info.get("sea_level_m", 0)), float(info.get("metres_per_pixel", 1))
    print(f"{folder}: {hm.shape[1]} x {hm.shape[0]} cells, {mpp} m each")

    t = time.time(); hm = shape_coasts(hm, sea, mpp); print(f"  coasts: {time.time() - t:.1f} s")
    if args.drops > 0:
        t = time.time(); hm = erode(hm, sea, args.drops, args.seed); print(f"  erosion: {time.time() - t:.1f} s")
    t = time.time()
    albedo, nm, rough = textures(hm, classes, sea, mpp, args.seed)
    to8 = lambda a: np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
    write_rgb_png(out / "albedo.png", to8(albedo))
    write_rgb_png(out / "normal.png", to8(nm))
    write_gray_png(out / "roughness.png", to8(rough))
    hm.astype("<f4").tofile(out / "height_eroded.r32")
    print(f"  textures: {time.time() - t:.1f} s")

    (out / "terrain.mtl").write_text(
        "newmtl terrain\nKd 1 1 1\nKs 0 0 0\nNs 10\n"
        "map_Kd albedo.png\nmap_Bump -bm 1 normal.png\nnorm normal.png\nmap_Pr roughness.png\n\n"
        "newmtl sea\nKd 0.02 0.09 0.12\nKs 0.5 0.5 0.5\nNs 400\nd 0.85\nPr 0.03\n")
    t = time.time()
    verts, tris = write_obj(out / "terrain.obj", hm, mpp, args.step, "terrain")
    half = (hm.shape[1] - 1) * mpp * 2
    (out / "sea.obj").write_text(
        f"mtllib terrain.mtl\no sea\nv {-half} {sea} {-half}\nv {half} {sea} {-half}\nv {half} {sea} {half}\nv {-half} {sea} {half}\n"
        "vn 0 1 0\nusemtl sea\nf 1//1 4//1 3//1 2//1\n")
    print(f"  mesh: {verts:,} vertices, {tris:,} triangles in {time.time() - t:.1f} s")
    print(f"done: {out}  (open terrain.obj in Blender; add sea.obj for the sea)")


if __name__ == "__main__":
    main()
