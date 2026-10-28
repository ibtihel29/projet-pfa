from ultralytics import YOLO
import cv2

# Charger le modèle
model = YOLO("runs/detect/train12/weights/best.pt")   # <-- mets ici le chemin de ton modèle

# Ouvrir la caméra (0 = webcam PC)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Erreur: Impossible d'ouvrir la caméra")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Faire la prédiction
    results = model(frame)

    # Afficher les résultats sur l'image
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Detection - Webcam", annotated_frame)

    # Quitter avec touche Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
