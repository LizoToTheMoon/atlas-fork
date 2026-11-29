# Atlas AI — trainable terrain-map prototype

Atlas AI currently contains a real, locally trained PyTorch segmentation model.
It is a research prototype—not yet a general-purpose map-making AI.

## What is neural and what is procedural?

The neural network is a small U-Net that learns to classify each map cell as
deep water, shallow water, beach, plains, forest, hills, mountains, or snow from
four input layers: elevation, land mask, shoreline distance, and a climate
control. The training script uses separate training, validation, and held-out
test examples; the best validation checkpoint is saved.

The starter examples and island/elevation guides are generated procedurally.
The neural network predicts the terrain classes from those guides. Thus the
result is a **procedural guide plus an actually trained neural terrain model**;
it is not a model that has learned real-world geography, free-form world layouts,
or natural-language instructions. Climate and landmass scale are numeric controls,
not natural-language understanding. The synthetic training rules also limit how
realistic and varied results can be.

## Install on Windows

Use Python 3.11 or 3.12 for broad PyTorch wheel availability. Open PowerShell in
this project folder (the folder containing `train.py`), then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, run commands using
`.\.venv\Scripts\python.exe` instead of `python`. PyTorch will use the CPU
automatically on a Windows computer without a compatible NVIDIA CUDA GPU. Intel
integrated graphics are not used for PyTorch acceleration in this setup.

If installation reports that no compatible PyTorch distribution is available,
install a supported Python version (3.11/3.12) and retry. PyTorch's official
installer guidance is at https://pytorch.org/get-started/locally/.

## Generate, train, and run the model

Run these commands from the same project folder, in order:

```powershell
python generate_data.py --count 600 --size 64
python train.py --epochs 12 --batch-size 8 --device cpu
python generate.py --seed 42 --climate 0.35 --landmass 1.0
```

The first training run can take a while on an Intel CPU. For a quick end-to-end
smoke run, generate 30 examples at size 16 and train for one epoch:

```powershell
python generate_data.py --count 30 --size 16
python train.py --epochs 1 --batch-size 2 --device cpu
python generate.py --seed 42 --size 16
```

The model's default training settings are available with
`python train.py --help`; `--device auto` selects CUDA when available and CPU
otherwise. To force CPU, use `--device cpu`.

## Generation controls

- `--seed 42`: make the procedural guide repeatable.
- `--size 96`: map width and height; must be at least 16 and divisible by 4.
- `--climate 0.0` to `--climate 1.0`: colder to warmer; changes the snowline.
- `--landmass 0.5` to `--landmass 1.4`: smaller to larger land shape.
- `--output output/my_map.png`: choose the PNG output path.

For example:

```powershell
python generate.py --seed 7 --size 96 --climate 0.1 --landmass 0.8 --output output/cold_island.png
```

## Export a world for a game engine (v0.3.1)

```powershell
python generate.py --render-source procedural --seed 42 --size 256 --export worlds/island42
```

This writes `height.png` (16-bit), `terrain.png`, `water.png` and `world.json` into the
folder: raw data a game engine can load, not just a picture. See `FIXES.md` for the format
and for the snow-line and river fixes in this version.

## Files created

- `data/maps.npz` — generated synthetic input/target pairs.
- `models/atlas_model.pt` — checkpoint with the best validation loss.
- `output/atlas_ai_map.png` — generated map preview.

## Run regression checks

```powershell
python -m unittest discover -s tests -v
```

## Current limitations / next milestones

There is no graphical interface, natural-language parser, real-world training
dataset, city/dungeon/video-game level generator, or 3D pipeline yet. The
current interface is command-line plus a saved PNG preview. Those features need
separate datasets, models, and validation; this prototype does not claim them.

## V0.4 visual upgrade

The procedural generator now mixes broad continents with island-rich
archipelagos, combines multiple noise scales, creates ridge-based mountain
chains, places lakes inland, and sends rivers downhill from high terrain.
The neural training remains a 10-class terrain classifier. The training loss
uses class balancing and label smoothing to improve rare terrain recall.

```powershell
python generate.py --render-source procedural --seed 42 --size 64 --climate 0.35 --landmass 1.0
python generate_data.py --count 600 --size 64 --seed 1234
python train.py --epochs 12 --batch-size 8 --device cpu
python generate.py --render-source neural --seed 42 --size 64 --climate 0.35 --landmass 1.0
```

Do not overwrite `models/atlas_v03_backup.pt`; it preserves the original v0.3
checkpoint. The new checkpoint will be saved as `models/atlas_model.pt` only
after the upgraded training run is started.
