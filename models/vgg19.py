import os
import pandas as pd
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# -------------------------------
# 1️⃣ Paramètres
# -------------------------------
IMAGE_SIZE = (128, 128)   # 🔥 réduit pour économiser RAM
BATCH_SIZE = 8            # 🔥 petit batch
EPOCHS = 25
DATASET_PATH = "dataset/train"

# -------------------------------
# 2️⃣ Générateurs (chargement par batch)
# -------------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# -------------------------------
# 3️⃣ Charger VGG19 pré-entraîné
# -------------------------------
base_model = VGG19(
    weights="imagenet",
    include_top=False,
    input_shape=(128, 128, 3)
)

# 🔥 Geler toutes les couches
for layer in base_model.layers:
    layer.trainable = False

# -------------------------------
# 4️⃣ Nouvelle tête
# -------------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)   # 🔥 beaucoup plus léger que Flatten
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(43, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------------
# 5️⃣ Compilation
# -------------------------------
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# 6️⃣ Entraînement
# -------------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# -------------------------------
# 7️⃣ Sauvegarde
# -------------------------------
os.makedirs("model", exist_ok=True)
model.save("model/VGG19_Model.h5")

# -------------------------------
# 8️⃣ Courbes Accuracy / Loss
# -------------------------------
evaluation = pd.DataFrame(history.history)

plt.figure()
evaluation[['accuracy','val_accuracy']].plot()
plt.title("Accuracy")
plt.savefig("accuracy19.png")
plt.close()

plt.figure()
evaluation[['loss','val_loss']].plot()
plt.title("Loss")
plt.savefig("loss19.png")
plt.close()

print("✅ Entraînement terminé avec succès !")
