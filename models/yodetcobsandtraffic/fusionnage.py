import os
import shutil
import uuid

# =========================
# PATHS
# =========================
dataset_map70 = "datasetmapillary"
dataset_obstacles = "obstacles/export_augmented"
output = "dataset_final3"

OFFSET = 42  # nombre de classes mapillary

# =========================
# CREATE OUTPUT STRUCTURE
# =========================
for split in ["train", "val"]:
    os.makedirs(f"{output}/images/{split}", exist_ok=True)
    os.makedirs(f"{output}/labels/{split}", exist_ok=True)

# =========================
# COPY MAPILLARY
# =========================
def copy_mapillary():
    for split in ["train", "val"]:
        img_src = os.path.join(dataset_map70, "images", split)
        lbl_src = os.path.join(dataset_map70, "labels", split)

        for file in os.listdir(img_src):
            if file.endswith((".jpg", ".png", ".jpeg")):

                # 🔥 éviter overwrite
                new_name = str(uuid.uuid4()) + "_" + file

                src_img = os.path.join(img_src, file)
                dst_img = os.path.join(output, "images", split, new_name)

                shutil.copy(src_img, dst_img)

                # label
                label_file = file.rsplit(".", 1)[0] + ".txt"
                src_label = os.path.join(lbl_src, label_file)

                if os.path.exists(src_label):
                    dst_label = os.path.join(output, "labels", split, new_name.rsplit(".",1)[0] + ".txt")
                    shutil.copy(src_label, dst_label)


# =========================
# REMAP LABELS
# =========================
def remap_labels(label_path, offset):
    new_lines = []

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0]) + offset
            new_lines.append(" ".join([str(class_id)] + parts[1:]))

    with open(label_path, "w") as f:
        f.write("\n".join(new_lines))


# =========================
# COPY OBSTACLES (CORRIGÉ)
# =========================
import random

def copy_obstacles():
    img_src = os.path.join(dataset_obstacles, "images", "train")
    lbl_src = os.path.join(dataset_obstacles, "labels", "train")

    files = [f for f in os.listdir(img_src) if f.endswith((".jpg", ".png", ".jpeg"))]

    random.shuffle(files)

    split_ratio = 0.8
    split_index = int(len(files) * split_ratio)

    train_files = files[:split_index]
    val_files = files[split_index:]

    for split, file_list in [("train", train_files), ("val", val_files)]:
        for file in file_list:

            new_name = str(uuid.uuid4()) + "_" + file

            src_img = os.path.join(img_src, file)
            dst_img = os.path.join(output, "images", split, new_name)

            shutil.copy(src_img, dst_img)

            label_file = file.rsplit(".", 1)[0] + ".txt"
            src_label = os.path.join(lbl_src, label_file)

            if os.path.exists(src_label):

                dst_label = os.path.join(output, "labels", split, new_name.rsplit(".",1)[0] + ".txt")

                shutil.copy(src_label, dst_label)

                remap_labels(dst_label, OFFSET)
# =========================
# RUN
# =========================
copy_mapillary()
copy_obstacles()

print("✅ Fusion terminée correctement !")