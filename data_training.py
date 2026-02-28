import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam
import os

# 📁 Dataset path
data_dir = 'data/'

# ✅ Check if data folder exists
if not os.path.exists(data_dir):
    print("❌ Data folder not found! Please run data_collection.py first.")
    exit()

# 🔄 Image Data Generator for training & validation
train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=(100, 100),
    batch_size=32,
    class_mode='binary',
    subset='training'
)

val_data = train_datagen.flow_from_directory(
    data_dir,
    target_size=(100, 100),
    batch_size=32,
    class_mode='binary',
    subset='validation'
)

# 🧠 CNN Model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(100,100,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification: Mask / No Mask
])

# ⚙️ Compile model
model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

# 🚀 Train model
model.fit(train_data, validation_data=val_data, epochs=10)

# 💾 Save model
model.save('mask_detector_model.h5')
print("✅ Model trained and saved as mask_detector_model.h5")
