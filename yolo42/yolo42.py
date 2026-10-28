import os
import shutil

# ===== CONFIG =====
src_dataset = "datasetmapillary"
dst_dataset = "dataset_42"

top_42 = [
15,5,10,12,14,21,31,34,40,50,55,
16,22,26,27,28,29,30,32,33,35,
36,37,38,39,41,42,43,45,46,47,
48,49,51,52,53,54,56,57,58,59,60
]

mapping = {old: new for new, old in enumerate(top_42)}

splits = ["train", "val"]

for split in splits:
    src_img = os.path.join(src_dataset, "images", split)
    src_lbl = os.path.join(src_dataset, "labels", split)

    dst_img = os.path.join(dst_dataset, "images", split)
    dst_lbl = os.path.join(dst_dataset, "labels", split)

    os.makedirs(dst_img, exist_ok=True)
    os.makedirs(dst_lbl, exist_ok=True)

    for file in os.listdir(src_lbl):
        if file.endswith(".txt"):
            lbl_path = os.path.join(src_lbl, file)
            img_path = os.path.join(src_img, file.replace(".txt", ".jpg"))

            with open(lbl_path, "r") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                parts = line.split()
                class_id = int(parts[0])

                if class_id in mapping:
                    parts[0] = str(mapping[class_id])
                    new_lines.append(" ".join(parts) + "\n")

            # 👉 garder seulement les images utiles
            if len(new_lines) > 0:
                shutil.copy(img_path, dst_img)

                with open(os.path.join(dst_lbl, file), "w") as f:
                    f.writelines(new_lines)

print("✅ Nouveau dataset 42 classes créé")