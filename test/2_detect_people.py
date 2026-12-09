
import cv2
import time
import torch
from ultralytics import YOLO

STREAM_URL = "http://192.168.1.39:81/stream"

# Select GPU if available
DEVICE = 0 if torch.cuda.is_available() else "cpu"

print("[INFO] Loading YOLO11n...")
print("[INFO] Processing device:", DEVICE)

# Load pretrained YOLO model
model = YOLO("yolo11n.pt")

print("[INFO] Connecting to ESP32...")

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("[ERROR] Unable to connect to camera")
    exit()

print("[SUCCESS] Camera connected!")
print("[INFO] Starting person detection...")

frame_count = 0
start_time = time.time()
fps = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("[WARNING] Frame not received")
        continue

    # Detect people only (COCO class 0)
    results = model.predict(
        frame,
        classes=[0],
        conf=0.40,
        device=DEVICE,
        verbose=False
    )

    # Draw bounding boxes
    annotated_frame = results[0].plot()

    frame_count += 1
    elapsed = time.time() - start_time

    if elapsed >= 1:
        fps = frame_count / elapsed
        frame_count = 0
        start_time = time.time()

    cv2.putText(
        annotated_frame,
        f"Detection FPS: {fps:.1f}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLO Person Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
