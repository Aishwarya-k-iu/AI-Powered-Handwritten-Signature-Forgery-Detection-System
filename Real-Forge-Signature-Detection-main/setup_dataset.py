#!/usr/bin/env python3
"""
Script to help set up the dataset for signature detection training.
This script will create the proper folder structure and help you organize your images.
"""

import os
import shutil
from pathlib import Path

def setup_dataset_structure():
    """Create the proper dataset structure for training"""
    
    # Define paths
    base_path = Path("Dataset")
    train_path = base_path / "Train"
    test_path = base_path / "Test"
    
    # Create directories
    directories = [
        base_path,
        train_path,
        train_path / "Real",
        train_path / "Forge", 
        test_path,
        test_path / "Real",
        test_path / "Forge"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")
    
    print("\nDataset structure created successfully!")
    print("Now you need to:")
    print("1. Add your REAL signature images to: Dataset/Train/Real/")
    print("2. Add your FORGED signature images to: Dataset/Train/Forge/")
    print("3. Add some test images to: Dataset/Test/Real/ and Dataset/Test/Forge/")
    print("\nSupported formats: .jpg, .jpeg, .png, .bmp")

def count_images():
    """Count images in each directory"""
    base_path = Path("Dataset")
    
    print("\nCurrent dataset status:")
    print("=" * 40)
    
    for split in ["Train", "Test"]:
        for category in ["Real", "Forge"]:
            path = base_path / split / category
            if path.exists():
                image_files = list(path.glob("*.jpg")) + list(path.glob("*.jpeg")) + list(path.glob("*.png")) + list(path.glob("*.bmp"))
                print(f"{split}/{category}: {len(image_files)} images")
            else:
                print(f"{split}/{category}: Directory not found")

if __name__ == "__main__":
    print("Setting up dataset structure for signature detection...")
    setup_dataset_structure()
    count_images()



