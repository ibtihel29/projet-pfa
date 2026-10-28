import os
import random
import shutil

images_path = "datasetmap70/images"
labels_path = "datasetmap70/txtsyolo"

train_img = "datasetmap70/images/train"
val_img = "datasetmap70/images/val"
train_lbl = "datasetmap70/labels/train"
val_lbl = "datasetmap70/labels/val"

for folder in [train_img, val_img, train_lbl, val_lbl]:
    os.makedirs(folder, exist_ok=True)

images = [f for f in os.listdir(images_path)
          if f.lower().endswith((".jpg", ".png", ".jpeg"))]

random.shuffle(images)

split_index = int(len(images) * 0.8)
train_files = images[:split_index]
val_files = images[split_index:]

def move_files(file_list, img_dest, lbl_dest):
    for file in file_list:
        label_file = file.rsplit(".", 1)[0] + ".txt"
        label_path = os.path.join(labels_path, label_file)

        if os.path.exists(label_path):
            shutil.move(os.path.join(images_path, file),
                        os.path.join(img_dest, file))
            shutil.move(label_path,
                        os.path.join(lbl_dest, label_file))
        else:
            print(f"⚠ Label manquant pour : {file}")

move_files(train_files, train_img, train_lbl)
move_files(val_files, val_img, val_lbl)

print("Division terminée ✅")
