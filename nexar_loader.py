#!/usr/bin/env python3
"""
Custom Nexar Dataset Loader for Enhanced Path Planning
Loads real Nexar videos directly from local files
"""
import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import decord
from PIL import Image

class NexarVideoReader:
    """Custom video reader for Nexar dataset"""
    
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.video_reader = decord.VideoReader(video_path)
        
    def __len__(self):
        return len(self.video_reader)
    
    def __getitem__(self, idx):
        frame = self.video_reader[idx]
        return frame.asnumpy()

def load_nexar_dataset_local(split: str = "test", max_samples: int = 5) -> List[Dict[str, Any]]:
    """Load Nexar dataset from local files"""
    
    dataset_path = Path("/mnt/storage1/shourovj/drivevlm/nexar_data")
    
    # Map splits to directories
    split_mapping = {
        "test": "test-public",
        "train": "train", 
        "validation": "test-private"
    }
    
    actual_split = split_mapping.get(split, split)
    split_path = dataset_path / actual_split
    
    if not split_path.exists():
        raise Exception(f"Split directory {split_path} not found")
    
    print(f"Loading videos from {split_path}")
    
    # Find all video files
    video_files = []
    for subdir in ["positive", "negative"]:
        subdir_path = split_path / subdir
        if subdir_path.exists():
            videos = list(subdir_path.glob("*.mp4"))
            video_files.extend(videos)
    
    if not video_files:
        raise Exception(f"No video files found in {split_path}")
    
    print(f"Found {len(video_files)} videos")
    
    # Load dataset
    dataset = []
    for i, video_path in enumerate(video_files[:max_samples]):
        try:
            # Determine label from directory structure
            label = 1 if "positive" in str(video_path) else 0
            
            # Create video reader
            video_reader = NexarVideoReader(str(video_path))
            
            # Create dataset item
            item = {
                "video": video_reader,
                "label": label,
                "time_of_event": None,  # Not available in test set
                "time_of_alert": None,  # Not available in test set
                "light_conditions": "Normal",  # Default
                "weather": "Unknown",  # Default
                "scene": "Unknown",  # Default
                "time_to_accident": None,  # Not available in test set
                "video_path": str(video_path)
            }
            
            dataset.append(item)
            print(f"Loaded video {i+1}/{min(max_samples, len(video_files))}: {video_path.name}")
            
        except Exception as e:
            print(f"Error loading video {video_path}: {e}")
            continue
    
    print(f"Successfully loaded {len(dataset)} videos")
    return dataset

def test_nexar_loader():
    """Test the Nexar dataset loader"""
    print("=== Testing Nexar Dataset Loader ===")
    
    try:
        # Load test dataset
        dataset = load_nexar_dataset_local(split="test", max_samples=2)
        
        print(f"\nDataset loaded successfully!")
        print(f"Number of samples: {len(dataset)}")
        
        for i, item in enumerate(dataset):
            print(f"\nSample {i}:")
            print(f"  Video path: {item['video_path']}")
            print(f"  Label: {item['label']}")
            print(f"  Video frames: {len(item['video'])}")
            
            # Test frame extraction
            if len(item['video']) > 0:
                frame = item['video'][0]
                print(f"  Frame shape: {frame.shape}")
                print(f"  Frame type: {type(frame)}")
        
        return True
        
    except Exception as e:
        print(f"Error testing dataset loader: {e}")
        return False

if __name__ == "__main__":
    test_nexar_loader()


