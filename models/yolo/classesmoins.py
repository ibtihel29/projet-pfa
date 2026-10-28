import os
import shutil

src_path = "obstacles/export"
dst_path = "obstacles/export_cleaned"

# mapping classes
class_mapping = {
    0: 0,   # biker
    1: 1,   # car
    2: 2,   # pedestrian
    10: 3   # truck
}

for split in ["train", "val"]:
    os.makedirs(f"{dst_path}/images/{split}", exist_ok=True)
    os.makedirs(f"{dst_path}/labels/{split}", exist_ok=True)

    image_dir = f"{src_path}/images/{split}"
    label_dir = f"{src_path}/labels/{split}"

    for file in os.listdir(image_dir):
        if file.endswith((".jpg", ".png")):
            
            img_src = os.path.join(image_dir, file)
            lbl_src = os.path.join(label_dir, file.replace(".jpg", ".txt").replace(".png", ".txt"))

            if not os.path.exists(lbl_src):
                continue

            new_lines = []

            with open(lbl_src, "r") as f:
                lines = f.readlines()

            for line in lines:
                parts = line.strip().split()
                class_id = int(parts[0])

                if class_id in class_mapping:
                    parts[0] = str(class_mapping[class_id])
                    new_lines.append(" ".join(parts))

            # ✅ garder seulement si au moins un objet utile
            if len(new_lines) > 0:
                shutil.copy(img_src, f"{dst_path}/images/{split}/{file}")

                with open(f"{dst_path}/labels/{split}/{file.replace('.jpg','.txt').replace('.png','.txt')}", "w") as f:
                    f.write("\n".join(new_lines))