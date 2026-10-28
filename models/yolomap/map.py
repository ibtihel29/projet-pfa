import os

# ====== CONFIG ======
dataset_path = "datasetmapillary"   # dossier principal
labels_dirs = [
    os.path.join(dataset_path, "labels/train"),
    os.path.join(dataset_path, "labels/val")
]

top_42 = [
15,5,10,12,14,21,31,34,40,50,55,
16,22,26,27,28,29,30,32,33,35,
36,37,38,39,41,42,43,45,46,47,
48,49,51,52,53,54,56,57,58,59,60
]

top_42 = list(map(str, top_42))

# ====== FILTRAGE ======
for labels_path in labels_dirs:
    for file in os.listdir(labels_path):
        if file.endswith(".txt"):
            file_path = os.path.join(labels_path, file)

            with open(file_path, "r") as f:
                lines = f.readlines()

            new_lines = []
            for line in lines:
                class_id = line.split()[0]
                if class_id in top_42:
                    new_lines.append(line)

            with open(file_path, "w") as f:
                f.writelines(new_lines)

print("Filtrage terminé ✅ (aucune image supprimée)")