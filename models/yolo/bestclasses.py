from ultralytics import YOLO
import os

def main():

    model_path = "runs/detect/train17/weights/best.pt"
    data_path = r"C:\ibtihelpersonnel\projetpfa\dataset_42\data42.yaml"
    threshold = 0.6

    # vérifier chemin
    if not os.path.exists(data_path):
        print("❌ data.yaml introuvable !")
        return

    model = YOLO(model_path)

    metrics = model.val(data=data_path, workers=0)

    cm = metrics.confusion_matrix.matrix
    names = model.names

    bad_classes = []

    for i in range(len(names)):
        acc = cm[i, i]

        print(names[i], ":", acc)

        if acc < threshold:
            bad_classes.append((names[i], acc))

    print("\nClasses faibles :")
    for c in bad_classes:
        print(c)


if __name__ == "__main__":
    main()