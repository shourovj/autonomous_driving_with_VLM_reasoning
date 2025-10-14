import argparse
from pathlib import Path

from datasets import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download Nexar Collision Prediction dataset to local cache dir")
    parser.add_argument("--cache-dir", type=str, required=True, help="Destination cache directory for HF datasets")
    parser.add_argument("--splits", type=str, default="train,validation,test", help="Comma-separated splits")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        print(f"Downloading split: {split}")
        try:
            ds = load_dataset(
                "nexar-ai/nexar_collision_prediction", 
                split=split, 
                cache_dir=str(cache_dir),
                trust_remote_code=True
            )
            # Just access dataset info to trigger download, avoid video decoding
            print(f"Split {split}: {len(ds)} samples")
            print(f"Features: {list(ds.features.keys())}")
        except Exception as e:
            print(f"Error loading split {split}: {e}")
    print("Done. Cached dataset at:", cache_dir)


if __name__ == "__main__":
    main()


