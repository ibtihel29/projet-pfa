import os
import cv2
import shutil
import random

src_img = "obstacles/export_cleaned/images/train"
src_lbl = "obstacles/export_cleaned/labels/train"

dst_img = "obstacles/export_augmented/images/train"
dst_lbl = "obstacles/export_augmented/labels/train"

os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_lbl, exist_ok=True)

def augment_image(image):
    aug_list = []

    # Flip horizontal
    aug_list.append(cv2.flip(image, 1))

    # Brightness
    bright = cv2.convertScaleAbs(image, alpha=1, beta=random.randint(-40, 40))
    aug_list.append(bright)

    # Blur
    blur = cv2.GaussianBlur(image, (5,5), 0)
    aug_list.append(blur)

    return aug_list

for file in os.listdir(src_img):
    if file.endswith(".jpg") or file.endswith(".png"):
        img_path = os.path.join(src_img, file)
        lbl_path = os.path.join(src_lbl, file.replace(".jpg", ".txt").replace(".png", ".txt"))

        image = cv2.imread(img_path)

        with open(lbl_path, "r") as f:
            lines = f.readlines()

        # check pedestrian (class 2)
        has_pedestrian = any([line.startswith("2 ") for line in lines])

        # copy original
        shutil.copy(img_path, os.path.join(dst_img, file))
        shutil.copy(lbl_path, os.path.join(dst_lbl, file))

        if has_pedestrian:
            augmented_images = augment_image(image)

            for i, aug in enumerate(augmented_images):
                new_name = file.replace(".jpg", f"_aug{i}.jpg").replace(".png", f"_aug{i}.png")

                cv2.imwrite(os.path.join(dst_img, new_name), aug)

                # ⚠️ IMPORTANT: pour flip, il faut modifier labels
                if i == 0:  # flip
                    new_lines = []
                    for line in lines:
                        parts = line.strip().split()
                        x = float(parts[1])
                        parts[1] = str(1 - x)  # flip horizontal
                        new_lines.append(" ".join(parts))
                else:
                    new_lines = lines

                with open(os.path.join(dst_lbl, new_name.replace(".jpg",".txt").replace(".png",".txt")), "w") as f:
                    f.writelines(new_lines)