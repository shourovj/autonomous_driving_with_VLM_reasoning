#!/usr/bin/env python3
"""
Download Nexar Collision Prediction dataset in videofolder format
"""
import argparse
from pathlib import Path
from datasets import load_dataset

def download_nexar_videofolder(output_dir: str = "/mnt/storage1/shourovj/drivevlm/data/nexar_collision_prediction"):
    """
    Download Nexar dataset in videofolder format for local use
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading Nexar dataset to: {output_path}")
    
    # Download train split
    print("Downloading train split...")
    train_ds = load_dataset("nexar-ai/nexar_collision_prediction", split="train")
    
    # Download validation split  
    print("Downloading validation split...")
    val_ds = load_dataset("nexar-ai/nexar_collision_prediction", split="validation")
    
    # Download test split
    print("Downloading test split...")
    test_ds = load_dataset("nexar-ai/nexar_collision_prediction", split="test")
    
    print(f"Dataset downloaded successfully!")
    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Test samples: {len(test_ds)}")
    
    # Save dataset info
    info_file = output_path / "dataset_info.txt"
    with open(info_file, "w") as f:
        f.write(f"Nexar Collision Prediction Dataset\n")
        f.write(f"Train samples: {len(train_ds)}\n")
        f.write(f"Validation samples: {len(val_ds)}\n")
        f.write(f"Test samples: {len(test_ds)}\n")
        f.write(f"Total samples: {len(train_ds) + len(val_ds) + len(test_ds)}\n")
    
    print(f"Dataset info saved to: {info_file}")

def main():
    parser = argparse.ArgumentParser(description="Download Nexar dataset in videofolder format")
    parser.add_argument("--output-dir", default="/mnt/storage1/shourovj/drivevlm/data/nexar_collision_prediction",
                       help="Output directory for dataset")
    
    args = parser.parse_args()
    
    download_nexar_videofolder(args.output_dir)

if __name__ == "__main__":
    main()
