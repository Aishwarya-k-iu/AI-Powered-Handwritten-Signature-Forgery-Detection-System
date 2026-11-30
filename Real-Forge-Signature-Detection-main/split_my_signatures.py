import os
import shutil
import random
from PIL import Image

# ==============================================
# CONFIGURATION
# ==============================================
SOURCE_DIR = "MySignatures"       # Folder containing your new signature images
DATASET_DIR = "Dataset"           # Existing dataset folder
SPLIT_RATIOS = {"Train": 0.7, "Val": 0.15, "Test": 0.15}
CATEGORIES = ["Real", "Forge"]
IMG_SIZE = (224, 224)             # Resize for CNN input

# ==============================================
# CREATE TARGET FOLDERS IF MISSING
# ==============================================
def create_dirs():
    for split in SPLIT_RATIOS.keys():
        for category in CATEGORIES:
            dest_path = os.path.join(DATASET_DIR, split, category)
            os.makedirs(dest_path, exist_ok=True)
    print("✅ Verified dataset directory structure.\n")

# ==============================================
# CONVERT IMAGE TO RGB (auto-handle RGBA, L)
# ==============================================
def convert_image(source_path, dest_path):
    try:
        img = Image.open(source_path)

        # Convert to RGB if needed
        if img.mode != "RGB":
            print(f"🔄 Converting {os.path.basename(source_path)} from {img.mode} → RGB")
            img = img.convert("RGB")

        # Resize
        img = img.resize(IMG_SIZE)
        img.save(dest_path)

    except Exception as e:
        print(f"⚠️ Skipped {source_path}: {e}")

# ==============================================
# SPLIT AND COPY IMAGES
# ==============================================
def split_and_copy():
    for category in CATEGORIES:
        src_folder = os.path.join(SOURCE_DIR, category)
        if not os.path.exists(src_folder):
            print(f"⚠️ Missing folder: {src_folder}")
            continue

        # Filter image files
        images = [f for f in os.listdir(src_folder)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)
        total = len(images)

        if total == 0:
            print(f"⚠️ No images found in {src_folder}")
            continue

        n_train = int(total * SPLIT_RATIOS["Train"])
        n_val = int(total * SPLIT_RATIOS["Val"])
        n_test = total - n_train - n_val

        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]

        print(f"\n📂 Category: {category}")
        print(f"   Total images: {total}")
        print(f"   ➜ Train: {len(train_imgs)}, Val: {len(val_imgs)}, Test: {len(test_imgs)}")

        # Copy and preprocess
        for split_name, img_list in zip(["Train", "Val", "Test"], [train_imgs, val_imgs, test_imgs]):
            for img_name in img_list:
                src_path = os.path.join(src_folder, img_name)
                dest_path = os.path.join(DATASET_DIR, split_name, category, img_name)

                # Avoid overwriting duplicates
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(img_name)
                    dest_path = os.path.join(DATASET_DIR, split_name, category, f"{base}_new{ext}")

                convert_image(src_path, dest_path)

        print(f"✅ Completed splitting and conversion for {category}\n")

# ==============================================
# MAIN EXECUTION
# ==============================================
if __name__ == "__main__":
    print("🔄 Preparing folders...")
    create_dirs()
    print("🧩 Splitting, resizing, converting images to RGB (224x224)...")
    split_and_copy()
    print("\n🎯 Done! All images are normalized to RGB (224x224) and merged into your dataset.")
