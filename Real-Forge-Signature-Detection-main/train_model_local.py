# ============================================
# train_model_local.py
# ============================================
# CNN-based Signature Forgery Detection Model Training Script
# Works directly with "signatures_keer/full_org" and "signatures_keer/full_forg"
# Automatically splits into Train/Val/Test sets
# ============================================

import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# ===============================
# Configuration
# ===============================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15

# Original dataset folders (your new data)
ORIGINAL_DATASET = "signatures_keer"
FORGED_DIR = os.path.join(ORIGINAL_DATASET, "full_forg")
REAL_DIR = os.path.join(ORIGINAL_DATASET, "full_org")

# Destination structured dataset
BASE_DIR = "Dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "Train")
VAL_DIR = os.path.join(BASE_DIR, "Val")
TEST_DIR = os.path.join(BASE_DIR, "Test")



# ===============================
# Step 2. Setup Data Generators
# ===============================
def setup_data_generators():
    """Prepare image generators with augmentation."""

    train_datagen = ImageDataGenerator(
        rescale=1.0/255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )
    val_test_datagen = ImageDataGenerator(rescale=1.0/255)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )
    val_gen = val_test_datagen.flow_from_directory(
        VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )
    test_gen = val_test_datagen.flow_from_directory(
        TEST_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical"
    )

    print(f"\n✅ Found {train_gen.samples} training images")
    print(f"✅ Found {val_gen.samples} validation images")
    print(f"✅ Found {test_gen.samples} test images")

    return train_gen, val_gen, test_gen

# ===============================
# Step 3. Define Transfer Learning Model (VGG16)
# ===============================
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

def build_model():
    """Builds a VGG16-based model for signature classification."""
    print("\n🔧 Using Transfer Learning (VGG16 Base Model)...")

    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False  # Freeze pretrained layers

    model = Sequential([
        base_model,
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model

# ===============================
# Step 4. Train Model
# ===============================
def train_model():
   # ensures Dataset/ structure exists

    print("\n🔄 Setting up data generators...")
    train_gen, val_gen, test_gen = setup_data_generators()

    print("\n🧠 Creating CNN model...")
    model = build_model()
 
    checkpoint = ModelCheckpoint(
        "forge_real_signature_model_best.h5",
        monitor="val_loss",
        verbose=1,
        save_best_only=True,
        mode="min"
    )
    early_stop = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

    print("\n🚀 Starting training...\n")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )

    print("\n✅ Training complete! Saving final model...")
    model.save("forge_real_signature_model_final.keras")   # modern Keras format
    model.save("forge_real_signature_model_final.h5")      # backward compatibility
    model.save_weights("forge_real_signature_model.weights.h5")  # ✅ correct extension
    print("✅ Models saved successfully.\n")


    return model, history

# ===============================
# Step 5. Run the Script
# ===============================
if __name__ == "__main__":
    train_model()
    

    # After training completes, evaluate
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.models import load_model

    print("\n🔍 Evaluating trained model on validation data...")

    val_datagen = ImageDataGenerator(rescale=1.0/255)
    val_generator = val_datagen.flow_from_directory(
        "Dataset/Val",
        target_size=(224, 224),
        batch_size=8,
        class_mode='categorical'
    )

    model = load_model("forge_real_signature_model_final.h5")
    loss, acc = model.evaluate(val_generator)
    print(f"\n✅ Validation Accuracy: {acc:.4f}, Validation Loss: {loss:.4f}")

