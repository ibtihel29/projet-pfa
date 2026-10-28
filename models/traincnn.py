import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.image import imread
import cv2

dir_path = 'dataset/Train'

image_shape = (32,32)
from PIL import Image
images = []
labels = []
for i in range(43):
    labels1 = dir_path + '/{0}'.format(i)
    image_path = os.listdir(labels1)
    for x in image_path:
        img = Image.open(labels1 + '/' + x)
        img = img.resize(image_shape)
        img = np.array(img)
        images.append(img)

        labels.append(i)


images = np.array(images)
labels = np.array(labels)

print("Images chargées :", images.shape)
print("Labels chargés :", labels.shape)

#Normalisation
images = images / 255.0

#Travailler sur de 2 classes seeulemennt de dataset

from tensorflow.keras.utils import to_categorical
labels = to_categorical(labels, num_classes=43)


# Nombre d'images à afficher par classe
num_samples = 5

# Diviser data train et validation
from sklearn.model_selection import train_test_split

X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)


# Modele cnn

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

model = Sequential()

model.add(Conv2D(filters = 64, kernel_size = (3,3), input_shape = (32,32,3), activation = 'relu', padding = 'same'))
model.add(MaxPool2D(pool_size=(2,2)))
model.add(Dropout(0.5))


model.add(Conv2D(filters = 128, kernel_size = (3,3), activation = 'relu'))
model.add(MaxPool2D(pool_size=(2,2)))
model.add(Dropout(0.5))


model.add(Conv2D(filters = 128, kernel_size = (3,3), activation = 'relu'))
model.add(MaxPool2D(pool_size=(2,2)))
model.add(Dropout(0.5))


model.add(Flatten())


model.add(Dense(128, activation = 'relu'))
model.add(Dropout(0.5))

model.add(Dense(43, activation = 'softmax'))
model.compile(optimizer='Adam',loss='categorical_crossentropy',metrics=['accuracy'])

model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val)
)
model.save('model/Model.h5')


evaluation = pd.DataFrame(model.history.history)
import matplotlib
matplotlib.use('Agg')  # Pas d’interface graphique
import matplotlib.pyplot as plt

# Accuracy
plt.figure()
evaluation[['accuracy','val_accuracy']].plot()
plt.title("Accuracy")
plt.savefig("accuracy1.png")  # Sauvegarde dans le dossier projet
plt.close()

# Loss
plt.figure()
evaluation[['loss','val_loss']].plot()
plt.title("Loss")
plt.savefig("loss1.png")
plt.close()


print("✅ Vérification terminée, dataset prêt pour l'entraînement")