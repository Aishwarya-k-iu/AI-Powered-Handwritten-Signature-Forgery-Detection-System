#!/usr/bin/env python3
"""
Simple training script for signature detection without data augmentation.
"""

import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, BatchNormalization, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Configuration
Image_Width = 512
Image_Height = 512
Image_Size = (Image_Width, Image_Height)
Image_Channel = 3
batch_size = 15
epochs = 10

# Dataset paths
train_path = 'Dataset/Train'
test_path = 'Dataset/Test'

def create_model():
    """Create the CNN model for signature detection"""
    model = Sequential()

    # Conv layer 1
    model.add(Conv2D(32, (3,3), activation='relu', input_shape=(Image_Width, Image_Height, Image_Channel)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    # Conv layer 2
    model.add(Conv2D(64, (3,3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    # Conv layer 3
    model.add(Conv2D(128, (3,3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    # Conv layer 4
    model.add(Conv2D(256, (3,3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    # Conv layer 5
    model.add(Conv2D(256, (3,3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    # Conv layer 6
    model.add(Conv2D(512, (3,3), activation='relu'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(pool_size=(2,2)))
    model.add(Dropout(0.25))

    model.add(Flatten())
    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))

    model.add(Dense(2, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    return model

def setup_data_generators():
    """Setup data generators for training and testing - NO AUGMENTATION"""
    
    # Simple data generator - only rescaling, no augmentation
    train_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        train_path,
        target_size=(Image_Width, Image_Height),
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    # Testing generator
    test_generator = test_datagen.flow_from_directory(
        test_path,
        target_size=(Image_Width, Image_Height),
        batch_size=batch_size,
        class_mode='categorical'
    )
    
    return train_generator, test_generator

def train_model():
    """Main training function"""
    
    print("Setting up dataset...")
    
    # Check if dataset exists
    if not os.path.exists(train_path):
        print(f"Error: Training dataset not found at {train_path}")
        return None
    
    if not os.path.exists(test_path):
        print(f"Error: Test dataset not found at {test_path}")
        return None
    
    print("Creating model...")
    model = create_model()
    
    print("Setting up data generators...")
    train_generator, test_generator = setup_data_generators()
    
    print(f"Found {train_generator.samples} training images")
    print(f"Found {test_generator.samples} test images")
    
    if train_generator.samples == 0:
        print("Error: No training images found!")
        return None
    
    # Callbacks
    checkpoint = ModelCheckpoint(
        'forge_real_signature_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max'
    )
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True
    )
    
    print("Starting training...")
    print(f"Training for {epochs} epochs...")
    
    # Train the model
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // batch_size,
        epochs=epochs,
        validation_data=test_generator,
        validation_steps=test_generator.samples // batch_size,
        callbacks=[checkpoint, early_stopping],
        verbose=1
    )
    
    # Save the final model
    model.save('forge_real_signature_model.h5')
    print("Model saved as 'forge_real_signature_model.h5'")
    
    return model, history

if __name__ == "__main__":
    print("Signature Detection Model Training (Simple Version)")
    print("=" * 50)
    
    # Check if we have images
    train_real_count = len([f for f in os.listdir('Dataset/Train/Real') if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    train_forge_count = len([f for f in os.listdir('Dataset/Train/Forge') if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    print(f"Training images found: {train_real_count} Real, {train_forge_count} Forge")
    
    if train_real_count == 0 or train_forge_count == 0:
        print("\nError: Not enough training images!")
        print("Please add signature images to:")
        print("- Dataset/Train/Real/ (for real signatures)")
        print("- Dataset/Train/Forge/ (for forged signatures)")
    else:
        print("Starting training...")
        model, history = train_model()
        
        if model is not None:
            print("\nTraining completed successfully!")
            print("You can now run your Flask app with the trained model.")



