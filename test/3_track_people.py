
import cv2
import time
import torch
from ultralytics import YOLO

STREAM_URL = "http://192.168.1.39:81/stream"

DEVICE = "cpu"

print("[INFO] Loading YOLO11n...")
model = YOLO("yolo11n.pt")

print("[INFO] Connecting to ESP32...")
cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("[ERROR] Camera connection failed")
    exit()

print("[SUCCESS] Camera connected!")
print("[INFO] Starting ByteTrack...")

frame_count = 0
start_time = time.time()
fps = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("[WARNING] Frame not received")
        continue

    # YOLO detection + ByteTrack tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.40,
        device=DEVICE,
        verbose=False
    )

    annotated_frame = results[0].plot()

    # Count currently tracked people
    tracked_people = 0

    if results[0].boxes.id is not None:
        tracked_people = len(results[0].boxes.id)

    frame_count += 1
    elapsed = time.time() - start_time

    if elapsed >= 1:
        fps = frame_count / elapsed
        frame_count = 0
        start_time = time.time()

    cv2.putText(
        annotated_frame,
        f"Tracked People: {tracked_people}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("ESP32 - YOLO ByteTrack", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
