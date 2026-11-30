import os
import random
import shutil

# Paths
source_dir = "Dataset"
target_dir = "Dataset"

# Folder names (capitalized)
classes = ["Real", "Forge"]

# Split ratios
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# Create target directories
for split in ["Train", "Val", "Test"]:
    for cls in classes:
        os.makedirs(os.path.join(target_dir, split, cls), exist_ok=True)

# Loop through each class (Real/Forge)
for cls in classes:
    class_path = os.path.join(source_dir, cls)
    images = os.listdir(class_path)
    random.shuffle(images)  # Shuffle for randomness

    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    # Split into Train/Val/Test
    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    # Copy files
    for img in train_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(target_dir, "Train", cls, img))
    for img in val_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(target_dir, "Val", cls, img))
    for img in test_imgs:
        shutil.copy(os.path.join(class_path, img), os.path.join(target_dir, "Test", cls, img))

print("✅ Dataset successfully split into Train, Val, and Test folders!")
