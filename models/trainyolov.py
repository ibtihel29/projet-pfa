

import os
import cv2
#transformer les images de .ppm a .jpg
folders = ["datasetgtsdb/TrainIJCNN2013", "datasetgtsdb/TestIJCNN2013"]
for folder in folders:
    output_folder = folder + "_jpg"
    os.makedirs(output_folder, exist_ok=True)
    for file in os.listdir(folder):
        if file.endswith(".ppm"):
            img = cv2.imread(os.path.join(folder, file))
            cv2.imwrite(os.path.join(output_folder, file.replace(".ppm", ".jpg")), img)

print("Conversion .ppm → .jpg terminée ✅")
#
