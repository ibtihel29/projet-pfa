import os
import cv2
import random

BASE_PATH = "datasetgtsdb"

# ⚠️ CHEMINS CORRIGÉS SELON TA STRUCTURE
TRAIN_PPM = os.path.join(BASE_PATH, "TrainIJCNN2013", "TrainIJCNN2013")
TEST_PPM  = os.path.join(BASE_PATH, "TestIJCNN2013", "TestIJCNN2013Download")
GT_FILE   = os.path.join(BASE_PATH, "gt.txt")

YOLO_BASE = os.path.join(BASE_PATH, "YOLO_dataset")

# Création des dossiers YOLO
os.makedirs(YOLO_BASE + "/images/train", exist_ok=True)
os.makedirs(YOLO_BASE + "/images/val", exist_ok=True)
os.makedirs(YOLO_BASE + "/labels/train", exist_ok=True)
os.makedirs(YOLO_BASE + "/labels/val", exist_ok=True)

print("Dossiers YOLO créés ✅")

# === Lire annotations ===
annotations = {}

with open(GT_FILE, "r") as f:
    for line in f:
        parts = line.strip().split(";")
        img = parts[0]
        x1, y1, x2, y2 = map(int, parts[1:5])
        cls = int(parts[5])

        if img not in annotations:
            annotations[img] = []
        annotations[img].append((x1, y1, x2, y2, cls))

print("Annotations chargées ✅")

# === Split train/val ===
images = list(annotations.keys())
random.shuffle(images)

split = int(0.8 * len(images))
train_imgs = images[:split]
val_imgs = images[split:]

def process(img_list, split_type):
    for img_name in img_list:

        # Chercher d’abord dans TRAIN
        img_path = os.path.join(TRAIN_PPM, img_name)

        # Si pas trouvé, chercher dans TEST
        if not os.path.exists(img_path):
            img_path = os.path.join(TEST_PPM, img_name)

        if not os.path.exists(img_path):
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue

        h, w, _ = image.shape
        new_name = img_name.replace(".ppm", ".jpg")

        # Sauvegarder image
        cv2.imwrite(f"{YOLO_BASE}/images/{split_type}/{new_name}", image)

        # Créer label YOLO
        with open(f"{YOLO_BASE}/labels/{split_type}/{new_name.replace('.jpg','.txt')}", "w") as f:
            for (x1,y1,x2,y2,cls) in annotations[img_name]:
                xc = ((x1+x2)/2)/w
                yc = ((y1+y2)/2)/h
                bw = (x2-x1)/w
                bh = (y2-y1)/h
                f.write(f"{cls} {xc} {yc} {bw} {bh}\n")

print("Création TRAIN...")
process(train_imgs, "train")

print("Création VAL...")
process(val_imgs, "val")

print("Dataset YOLO prêt ✅")