import os

def count_files(path):
    total = 0
    for root, _, files in os.walk(path):
        total += len(files)
    return total

print("Mapillary train images:", len(os.listdir("datasetmapillary/images/train")))
print("Obstacles images:", len(os.listdir("obstacles/export_augmented/images")))
print("FINAL train images:", len(os.listdir("dataset_final3/images/train")))
