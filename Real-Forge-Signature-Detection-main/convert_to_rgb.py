from PIL import Image
import os

# 🔹 Folder where your new signature images are stored
# Example: put your raw signature images in "MySignatures" folder inside your project
input_folder = "MySignatures"
output_folder = "Converted_Signatures"

# 🔹 Create output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# 🔹 Loop through each image in the folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        img_path = os.path.join(input_folder, filename)
        img = Image.open(img_path)

        # Convert to RGB (important)
        img = img.convert("RGB")

        # Resize to match model input size (224x224)
        img = img.resize((224, 224))

        # Save converted image in new folder
        save_path = os.path.join(output_folder, filename)
        img.save(save_path)

        print(f"✅ Converted and saved: {save_path}")

print("\n🎉 All images converted successfully! Saved in 'Converted_Signatures' folder.")
