import os
import shutil
import random

# chemins
dataset_map70 = "datasetmapillary"
dataset_obstacles = "obstacles/export_augmented"

output = "dataset_final3"

# nombre de classes
OFFSET = 76  # datasetmap70 a 76 classes

# créer structure finale
for split in ["train", "val"]:
    os.makedirs(f"{output}/images/{split}", exist_ok=True)
    os.makedirs(f"{output}/labels/{split}", exist_ok=True)


# =========================
# 1. COPIER datasetmap70
# =========================
def copy_map70():
    for split in ["train", "val"]:
        img_src = os.path.join(dataset_map70, "images", split)
        label_src = os.path.join(dataset_map70, "labels", split)

        for file in os.listdir(img_src):
            if file.endswith((".jpg", ".png", ".jpeg")):

                src_img = os.path.join(img_src, file)
                dst_img = os.path.join(output, "images", split, file)

                shutil.copy(src_img, dst_img)

                # label
                label_file = file.replace(".jpg", ".txt").replace(".png", ".txt")
                src_label = os.path.join(label_src, label_file)

                if os.path.exists(src_label):
                    shutil.copy(src_label, os.path.join(output, "labels", split, label_file))


# =========================
# 2. RE-MAPPER LABEL
# =========================
def remap_labels(label_path, offset):
    new_lines = []

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0]) + offset
            new_line = " ".join([str(class_id)] + parts[1:])
            new_lines.append(new_line)

    with open(label_path, "w") as f:
        f.write("\n".join(new_lines))


# =========================
# 3. COPIER obstacles
# =========================
def copy_obstacles():
    images = os.path.join(dataset_obstacles, "images")
    labels = os.path.join(dataset_obstacles, "labels")

    if not os.path.exists(images):
        raise Exception(f"Dossier images introuvable: {images}")
    if not os.path.exists(labels):
        raise Exception(f"Dossier labels introuvable: {labels}")

    files = [f for f in os.listdir(images) if f.endswith((".jpg", ".png", ".jpeg"))]

    random.shuffle(files)

    split_ratio = 0.8
    split_index = int(len(files) * split_ratio)

    train_files = files[:split_index]
    val_files = files[split_index:]

    for split, file_list in [("train", train_files), ("val", val_files)]:
        for file in file_list:
            src_img = os.path.join(images, file)
            dst_img = os.path.join(output, "images", split, file)

            shutil.copy(src_img, dst_img)

            label_file = file.rsplit(".", 1)[0] + ".txt"
            src_label = os.path.join(labels, label_file)

            if os.path.exists(src_label):
                dst_label = os.path.join(output, "labels", split, label_file)

                shutil.copy(src_label, dst_label)

                remap_labels(dst_label, OFFSET)

# =========================
# RUN
# =========================
copy_map70()
copy_obstacles()

print("✅ Fusion terminée !")