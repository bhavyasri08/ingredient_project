import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
from tensorflow.keras.preprocessing import image

# Dataset path
dataset_path = "dataset"

# Image generator (NO validation split)
datagen = ImageDataGenerator(rescale=1./255)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(128,128),
    batch_size=4,
    class_mode="categorical"
)

# CNN Model
model = models.Sequential([
    layers.Input(shape=(128,128,3)),
    layers.Conv2D(16,(3,3),activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32,(3,3),activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64,activation="relu"),
    layers.Dense(train_data.num_classes,activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model (small epochs for milestone)
model.fit(train_data, epochs=3)

# Test with new image
img = image.load_img("images/test.jpg", target_size=(128,128))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

class_names = list(train_data.class_indices.keys())

predicted_class = class_names[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\nPredicted Ingredient:", predicted_class)
print("Confidence:", round(confidence,2), "%")