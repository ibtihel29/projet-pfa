import os

labels_path = "datasetmapillary/labels/train"
classes = set()

for file in os.listdir(labels_path):
    if file.endswith(".txt"):
        with open(os.path.join(labels_path, file)) as f:
            for line in f:
                classes.add(int(line.split()[0]))

print("Classes trouvées:", sorted(classes))
print("Nombre de classes:", len(classes))