
import cv2
import time
import torch

from ultralytics import YOLO
from line_counter_4_a import LineCounter


# Configuration
STREAM_URL = "http://192.168.1.39:81/stream"
DEVICE = "cpu"

print("[INFO] Loading YOLO11n...")

model = YOLO("yolo11n.pt")

print("[INFO] Initializing people counter...")

counter = LineCounter(
    line_position=0.50,
    dead_zone_ratio=0.03,
    max_missing_frames=60
)

print("[INFO] Connecting to ESP32...")

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():
    print("[ERROR] Unable to connect to ESP32")
    exit()

print("[SUCCESS] Camera connected!")
print("[INFO] People counting started")

frame_count = 0
start_time = time.time()
fps = 0


while True:

    ret, frame = cap.read()

    if not ret:
        print("[WARNING] Frame not received")
        continue

    height, width = frame.shape[:2]

    # YOLO + ByteTrack
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        classes=[0],
        conf=0.40,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    # Extract tracking IDs and bounding boxes
    tracks = []

    if result.boxes.id is not None:

        track_ids = result.boxes.id.cpu().tolist()
        boxes = result.boxes.xyxy.cpu().tolist()

        for track_id, box in zip(track_ids, boxes):

            x1, y1, x2, y2 = box

            center_x = (x1 + x2) / 2

            tracks.append((track_id, center_x))

    # Update directional counter
    counter.update(tracks, width)

    # Draw YOLO tracking information
    annotated_frame = result.plot()

    # Draw counting line and counters
    annotated_frame = counter.draw(annotated_frame)

    # Calculate processing FPS
    frame_count += 1
    elapsed = time.time() - start_time

    if elapsed >= 1:

        fps = frame_count / elapsed

        frame_count = 0
        start_time = time.time()

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    cv2.imshow(
        "ESP32 - People Counting System",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# Final statistics
print("\n========== FINAL COUNT ==========")
print("People IN :", counter.people_in)
print("People OUT:", counter.people_out)
print("Net Count :", counter.net_count)
print("=================================")

cap.release()
cv2.destroyAllWindows()
