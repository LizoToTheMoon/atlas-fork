import argparse
from pathlib import Path
import numpy as np
from atlas_ai.data import create_dataset

def main():
    parser = argparse.ArgumentParser(description="Create synthetic map training examples.")
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.count < 30 or args.size < 16 or args.size % 4 != 0:
        raise SystemExit("Use count >= 30 and size >= 16, divisible by 4.")
    x, y = create_dataset(args.count, args.size, args.seed)
    Path("data").mkdir(exist_ok=True)
    np.savez_compressed("data/maps.npz", inputs=x, targets=y)
    print(f"Saved {args.count} maps at {args.size}x{args.size} to data/maps.npz")

if __name__ == "__main__":
    main()
