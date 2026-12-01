import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from atlas_ai.data import make_example, TERRAIN_NAMES, DEFAULT_MAP_SIZE
from atlas_ai.export import export_world
from atlas_ai.seeds import random_seed, seed_from_text


def main():
    parser = argparse.ArgumentParser(
        description="Generate a map with the trained Atlas AI model."
    )

    parser.add_argument("--seed", default=None,
                        help="a number (0 .. 18446744073709551615) or any text, e.g. ayaan; none: a random world")
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Map width/height in pixels, divisible by 4 (default: 2048 for procedural "
             "maps, 1 m per pixel on a 2 km world; 64 for neural, the size it was trained on)",
    )
    parser.add_argument(
        "--climate",
        type=float,
        default=0.5,
        help="0=cold, 1=warm",
    )
    parser.add_argument(
        "--landmass",
        type=float,
        default=0.9,
        help="Land scale from 0.5 to 1.4",
    )
    parser.add_argument(
        "--output",
        default="output/atlas_ai_map.png",
    )
    parser.add_argument(
        "--render-source",
        choices=("neural", "procedural"),
        default="neural",
        help="neural loads the trained checkpoint; procedural previews labels directly",
    )
    parser.add_argument(
        "--export",
        default=None,
        metavar="FOLDER",
        help="also save the world as data for a game engine: height.png (16-bit), "
             "terrain.png, water.png and world.json in FOLDER",
    )
    parser.add_argument(
        "--style",
        choices=("satellite", "classes"),
        default="satellite",
        help="satellite: realistic colours with hillshading; classes: one flat colour per terrain class",
    )
    parser.add_argument("--world-size", type=float, default=2048.0, help="world width in metres (export)")
    parser.add_argument("--height-m", type=float, default=400.0, help="height of the highest peak in metres (export)")
    parser.add_argument("--depth-m", type=float, default=60.0, help="depth of the deepest sea in metres (export)")

    args = parser.parse_args()
    if args.world_size <= 0 or args.height_m <= 0 or args.depth_m <= 0:
        raise SystemExit("--world-size, --height-m and --depth-m must be positive.")

    # Validate map size. (The neural model was trained on 64x64 maps; running it on a
    # 2048 map works but needs several GB of memory on the CPU, so it isn't the default.)
    size = args.size or (DEFAULT_MAP_SIZE if args.render_source == "procedural" else 64)

    if size < 16 or size % 4:
        raise SystemExit(
            "Map size must be at least 16 and divisible by 4."
        )

    # Validate climate.
    if not 0.0 <= args.climate <= 1.0:
        raise SystemExit(
            "Climate must be between 0 (cold) and 1 (warm)."
        )

    # Validate landmass.
    if not 0.5 <= args.landmass <= 1.4:
        raise SystemExit(
            "Landmass must be between 0.5 and 1.4."
        )

    # Set random seed.
    # (64-bit seeds: about 18 quintillion worlds; words work too)
    seed_text = args.seed
    seed = seed_from_text(seed_text) if seed_text is not None else random_seed()
    if seed_text is not None and not str(seed_text).strip().isdigit():
        print(f"Seed '{seed_text}' is world number {seed}")

    rng = np.random.default_rng(seed)

    # Create the input map and, optionally, preview the procedural labels directly.
    guide, procedural_prediction = make_example(
        size,
        rng,
        climate=args.climate,
        landmass=args.landmass,
    )

    if args.render_source == "procedural":
        prediction = procedural_prediction
        title_source = "Procedural Atlas Preview"
        model_path = None
    else:
        title_source = "Neural Terrain"
        model_path = Path("models/atlas_model.pt")
        if not model_path.exists():
            raise SystemExit("Trained model not found. Run python train.py first.")

        # (PyTorch is only needed here, so procedural previews and exports work without it)
        import torch
        from atlas_ai.model import AtlasNet

        # Select device and load the trained checkpoint.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)

        model = AtlasNet(
            num_classes=checkpoint.get("num_classes", 10),
            in_channels=checkpoint.get("in_channels", 6),
        ).to(device)

        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise SystemExit(
                "This checkpoint is incompatible with the current model. "
                "Rebuild the dataset and retrain with:\n"
                "python generate_data.py --count 600 --size 64\n"
                "python train.py"
            ) from exc

        model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(guide[None]).to(device)
            prediction = model(tensor).argmax(dim=1)[0].cpu().numpy()

    # Terrain colour palette.
    colors = [
        "#082F49",  # Deep ocean
        "#1D7FA5",  # Coastal shelf
        "#E8D49A",  # Beach
        "#A5A95B",  # Plains
        "#4D7A3A",  # Forest
        "#CFAE62",  # Desert
        "#8B7A63",  # Hills
        "#74746F",  # Mountains
        "#F4F1E8",  # Snow and ice
        "#55B5D8",  # Rivers
    ]

    # Prepare output location.
    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Render the map.
    plt.figure(figsize=(8, 8))

    if args.style == "satellite":
        # what it would look like from space (atlas_ai/colorize.py)
        from atlas_ai.colorize import satellite_colors
        from atlas_ai.export import world_heights
        heights = world_heights(guide, args.height_m, args.depth_m)
        plt.imshow(satellite_colors(guide, prediction, heights, args.world_size / size, seed), interpolation="antialiased")
    else:
        plt.imshow(
            prediction,
            cmap=ListedColormap(colors),
            vmin=0,
            vmax=9,
            interpolation="nearest",
        )

    plt.title(
        f"Atlas AI — {title_source} | climate {args.climate:.2f}"
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close()

    # Display results.
    print(
        f"Generated {title_source.lower()} map with seed {seed}: {output_path}"
    )

    print(
        "Terrain classes:",
        ", ".join(TERRAIN_NAMES),
    )

    if args.export:
        folder = export_world(
            args.export,
            guide,
            prediction,
            seed=seed,
            seed_text=seed_text,
            climate=args.climate,
            landmass=args.landmass,
            source=args.render_source,
            world_size_m=args.world_size,
            height_m=args.height_m,
            depth_m=args.depth_m,
        )
        print(f"Exported world data (height.png, terrain.png, water.png, world.json) to {folder}")


if __name__ == "__main__":
    main()
