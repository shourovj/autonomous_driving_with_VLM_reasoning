#!/usr/bin/env python3
"""
Download Nexar Collision Prediction Dataset
Based on the official Hugging Face documentation
"""
import os
import subprocess
from pathlib import Path

def download_nexar_dataset():
    """Download the Nexar dataset using git lfs"""
    
    dataset_dir = Path("/mnt/storage1/shourovj/drivevlm/nexar_data")
    dataset_dir.mkdir(exist_ok=True)
    
    print("🚗 Downloading Nexar Collision Prediction Dataset...")
    print(f"📁 Dataset will be saved to: {dataset_dir}")
    
    # Clone the dataset repository
    repo_url = "https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction"
    
    try:
        print("📥 Cloning dataset repository...")
        subprocess.run([
            "git", "clone", repo_url, str(dataset_dir)
        ], check=True)
        
        print("✅ Dataset downloaded successfully!")
        print(f"📊 Dataset location: {dataset_dir}")
        
        # List the contents
        print("\n📋 Dataset contents:")
        for item in dataset_dir.iterdir():
            if item.is_dir():
                print(f"  📁 {item.name}/")
            else:
                size_mb = item.stat().st_size / (1024 * 1024)
                print(f"  📄 {item.name} ({size_mb:.1f} MB)")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to download dataset: {e}")
        print("💡 Try running: git lfs install")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def check_dataset_structure():
    """Check if the dataset has the correct structure"""
    
    dataset_dir = Path("/mnt/storage1/shourovj/drivevlm/nexar_data")
    
    if not dataset_dir.exists():
        print("❌ Dataset directory not found!")
        return False
    
    # Check for expected structure
    expected_files = ["train", "test", "validation"]
    found_files = []
    
    for item in dataset_dir.iterdir():
        if item.is_dir():
            found_files.append(item.name)
    
    print(f"📋 Found directories: {found_files}")
    
    # Check if we have video files
    video_count = 0
    for split in ["train", "test", "validation"]:
        split_dir = dataset_dir / split
        if split_dir.exists():
            videos = list(split_dir.glob("*.mp4"))
            video_count += len(videos)
            print(f"  📁 {split}/: {len(videos)} videos")
    
    print(f"🎥 Total videos found: {video_count}")
    
    if video_count > 0:
        print("✅ Dataset structure looks correct!")
        return True
    else:
        print("❌ No videos found in dataset!")
        return False

def main():
    print("=== Nexar Dataset Downloader ===")
    
    # Check if dataset already exists
    dataset_dir = Path("/mnt/storage1/shourovj/drivevlm/nexar_data")
    if dataset_dir.exists() and any(dataset_dir.iterdir()):
        print("📁 Dataset directory already exists!")
        if check_dataset_structure():
            print("✅ Dataset appears to be complete!")
            return
        else:
            print("⚠️ Dataset structure incomplete, re-downloading...")
    
    # Download the dataset
    if download_nexar_dataset():
        check_dataset_structure()
    else:
        print("❌ Failed to download dataset!")
        print("💡 Manual download instructions:")
        print("   1. Install git-lfs: sudo apt install git-lfs")
        print("   2. Run: git lfs install")
        print("   3. Clone: git clone https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction nexar_data")

if __name__ == "__main__":
    main()
