import os
import random
import shutil

# dossier principal
base_path = r"obstacles/export"

images_path = os.path.join(base_path, "images")
labels_path = os.path.join(base_path, "labels")

train_img = os.path.join(images_path, "train")
val_img = os.path.join(images_path, "val")

train_lbl = os.path.join(labels_path, "train")
val_lbl = os.path.join(labels_path, "val")

# créer dossiers
os.makedirs(train_img, exist_ok=True)
os.makedirs(val_img, exist_ok=True)
os.makedirs(train_lbl, exist_ok=True)
os.makedirs(val_lbl, exist_ok=True)

# lister images
images = [f for f in os.listdir(images_path)
          if f.endswith((".jpg", ".png", ".jpeg"))]

random.shuffle(images)

split = int(0.8 * len(images))

train_files = images[:split]
val_files = images[split:]


def move_files(file_list, img_dest, lbl_dest):
    for file in file_list:
        name = os.path.splitext(file)[0]

        img_src = os.path.join(images_path, file)
        lbl_src = os.path.join(labels_path, name + ".txt")

        if os.path.exists(img_src):
            shutil.move(img_src, os.path.join(img_dest, file))

        if os.path.exists(lbl_src):
            shutil.move(lbl_src, os.path.join(lbl_dest, name + ".txt"))


move_files(train_files, train_img, train_lbl)
move_files(val_files, val_img, val_lbl)

print("Done ✔ Dataset YOLO ready")