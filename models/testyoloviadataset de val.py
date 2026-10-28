"""
Test YOLOv8n - 10 images aléatoires du dataset de validation
Affiche les résultats de détection image par image
"""

import os
import random
import glob
from pathlib import Path

# ─────────────────────────────────────────────
# ⚙️  CONFIGURATION  ← modifie ces 3 lignes
# ─────────────────────────────────────────────
MODEL_PATH   = "runs/detect/train12/weights/bestt.pt"          # chemin vers ton modèle .pt
VAL_IMG_DIR  = "datasetmap70/images/val"  # dossier contenant les images de validation
CONF_THRESH  = 0.25               # seuil de confiance (0.0 → 1.0)
# ─────────────────────────────────────────────

import sys

def check_dependencies():
    """Vérifie que ultralytics et opencv sont installés."""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌  ultralytics non installé. Lance : pip install ultralytics")
        sys.exit(1)
    try:
        import cv2
    except ImportError:
        print("❌  opencv-python non installé. Lance : pip install opencv-python")
        sys.exit(1)


def get_random_images(val_dir: str, n: int = 10):
    """Retourne n images choisies aléatoirement dans le dossier val."""
    extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]
    all_images = []
    for ext in extensions:
        all_images.extend(glob.glob(os.path.join(val_dir, "**", ext), recursive=True))
        all_images.extend(glob.glob(os.path.join(val_dir, ext)))

    all_images = list(set(all_images))  # dédoublonner

    if not all_images:
        print(f"❌  Aucune image trouvée dans : {val_dir}")
        sys.exit(1)

    if len(all_images) < n:
        print(f"⚠️  Seulement {len(all_images)} images disponibles (demandé : {n}). Toutes utilisées.")
        n = len(all_images)

    selected = random.sample(all_images, n)
    return selected


def run_detection(model_path: str, image_paths: list, conf: float):
    """Lance la détection et affiche les résultats."""
    from ultralytics import YOLO
    import cv2

    print(f"\n{'═'*60}")
    print(f"  🔍  Test YOLOv8n")
    print(f"  📦  Modèle  : {model_path}")
    print(f"  📂  Images  : {len(image_paths)}")
    print(f"  🎯  Conf    : {conf}")
    print(f"{'═'*60}\n")

    # Chargement du modèle
    print("⏳  Chargement du modèle...")
    model = YOLO(model_path)
    class_names = model.names  # dict {id: nom_classe}
    print(f"✅  Modèle chargé  —  {len(class_names)} classe(s) : {list(class_names.values())}\n")

    total_detections = 0
    summary = []

    for idx, img_path in enumerate(image_paths, 1):
        img_name = Path(img_path).name
        print(f"─── Image {idx:02d}/{len(image_paths)} : {img_name}")

        # Inférence
        results = model(img_path, conf=conf, verbose=False)
        result  = results[0]

        boxes   = result.boxes
        nb_det  = len(boxes) if boxes is not None else 0
        total_detections += nb_det

        if nb_det == 0:
            print(f"     ⚪  Aucune détection\n")
            summary.append({"image": img_name, "detections": 0, "details": []})
            continue

        # Affichage détail par détection
        details = []
        for box in boxes:
            cls_id = int(box.cls[0])
            conf_val = float(box.conf[0])
            label  = class_names.get(cls_id, f"class_{cls_id}")
            xyxy   = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [round(v) for v in xyxy]
            w = x2 - x1
            h = y2 - y1
            print(f"     🟢  {label:<20} conf={conf_val:.2f}  bbox=({x1},{y1}) {w}×{h}px")
            details.append({"class": label, "conf": conf_val, "bbox": [x1, y1, x2, y2]})

        print()
        summary.append({"image": img_name, "detections": nb_det, "details": details})

        # Sauvegarde image annotée
        output_dir = "yolo_test_results"
        os.makedirs(output_dir, exist_ok=True)
        annotated  = result.plot()          # image BGR avec boîtes dessinées
        out_path   = os.path.join(output_dir, f"result_{idx:02d}_{img_name}")
        cv2.imwrite(out_path, annotated)

    # ── Résumé global ──────────────────────────────────────────
    print(f"\n{'═'*60}")
    print(f"  📊  RÉSUMÉ GLOBAL")
    print(f"{'═'*60}")
    print(f"  Images testées       : {len(image_paths)}")
    print(f"  Total détections     : {total_detections}")
    avg = total_detections / len(image_paths)
    print(f"  Moy. det./image      : {avg:.1f}")

    # Comptage par classe
    class_counter = {}
    for item in summary:
        for det in item["details"]:
            c = det["class"]
            class_counter[c] = class_counter.get(c, 0) + 1

    if class_counter:
        print(f"\n  Détections par classe :")
        for cls, count in sorted(class_counter.items(), key=lambda x: -x[1]):
            print(f"    • {cls:<22} : {count}")

    print(f"\n  📁  Images annotées sauvegardées dans : yolo_test_results/")
    print(f"{'═'*60}\n")

    return summary


# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    check_dependencies()

    # Vérification des chemins
    if not os.path.isfile(MODEL_PATH):
        print(f"❌  Modèle introuvable : {MODEL_PATH}")
        print("    → Modifie MODEL_PATH en haut du script.")
        sys.exit(1)

    if not os.path.isdir(VAL_IMG_DIR):
        print(f"❌  Dossier images introuvable : {VAL_IMG_DIR}")
        print("    → Modifie VAL_IMG_DIR en haut du script.")
        sys.exit(1)

    # Sélection aléatoire de 10 images
    images = get_random_images(VAL_IMG_DIR, n=10)

    print("🎲  Images sélectionnées aléatoirement :")
    for i, p in enumerate(images, 1):
        print(f"   {i:02d}. {Path(p).name}")

    # Lancement de la détection
    run_detection(MODEL_PATH, images, CONF_THRESH)