import os
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam
dir_path = 'dataset/train'
image_shape = (224, 224)

images = []
labels = []

for i in range(43):
    class_path = os.path.join(dir_path, str(i))
    for img_name in os.listdir(class_path):
        img = Image.open(os.path.join(class_path, img_name))
        img = img.resize(image_shape)
        img = np.array(img)
        images.append(img)
        labels.append(i)

images = np.array(images, dtype="float32")
labels = np.array(labels)

print("Images :", images.shape)
print("Labels :", labels.shape)

# Normalisation
images = images / 255.0

# One-hot encoding
labels = to_categorical(labels, num_classes=43)

# Split train / validation
X_train, X_val, y_train, y_val = train_test_split(
    images, labels, test_size=0.2, random_state=42
)
base_model = VGG16(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Geler les couches convolutionnelles
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = Flatten()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(43, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()
history = model.fit(
    X_train, y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_val, y_val)
)

model.save("model/VGG16_Model.h5")
evaluation = pd.DataFrame(history.history)

plt.figure()
evaluation[['accuracy','val_accuracy']].plot()
plt.title("Accuracy")
plt.savefig("accuracy2.png")
plt.close()

plt.figure()
evaluation[['loss','val_loss']].plot()
plt.title("Loss")
plt.savefig("loss2.png")
plt.close()

print("✅ Entraînement VGG16 terminé avec succès")

