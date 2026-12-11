
import cv2
import time
import torch
import json

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from line_counter_4_a import LineCounter


# ==================================================
# CONFIGURATION
# ==================================================

STREAM_URL = "http://192.168.1.22:81/stream"
DEVICE = "cpu"

DEVICE_ID = "CAM_001"
COUNTRY = "India"

LOG_INTERVAL_SECONDS = 300  # 5 minutes

LOG_DIR = Path(__file__).resolve().parent / "footfall_logs"
LOG_DIR.mkdir(exist_ok=True)


# ==================================================
# JSON LOGGING FUNCTIONS
# ==================================================

def get_local_datetime():
    return datetime.now().astimezone()


def get_log_file(current_time):

    date_string = current_time.strftime("%Y-%m-%d")

    return LOG_DIR / f"footfall_{date_string}.json"


def load_daily_counts(current_time):

    log_file = get_log_file(current_time)

    if not log_file.exists():
        return 0, 0

    try:
        with open(log_file, "r", encoding="utf-8") as file:
            data = json.load(file)

        records = data.get("records", [])

        if not records:
            return 0, 0

        latest_record = records[-1]

        print("[INFO] Previous daily counts found.")

        return (
            latest_record["people_in"],
            latest_record["people_out"]
        )

    except (json.JSONDecodeError, KeyError, ValueError) as error:

        print(f"[WARNING] Unable to restore previous counts: {error}")
        return 0, 0


def save_snapshot(counter):

    current_time = get_local_datetime()
    log_file = get_log_file(current_time)

    record = {
        "timestamp": current_time.isoformat(),
        "date": current_time.strftime("%Y-%m-%d"),
        "timezone": current_time.tzname(),
        "utc_offset": current_time.strftime("%z"),
        "country": COUNTRY,

        "people_in": counter.people_in,
        "people_out": counter.people_out,
        "net_count": counter.net_count
    }

    # Load existing daily records
    if log_file.exists():

        try:
            with open(log_file, "r", encoding="utf-8") as file:
                data = json.load(file)

        except json.JSONDecodeError:

            print("[WARNING] Existing JSON file is corrupted.")
            data = {
                "device_id": DEVICE_ID,
                "records": []
            }

    else:

        data = {
            "device_id": DEVICE_ID,
            "records": []
        }

    # Append current snapshot
    data["records"].append(record)

    # Save updated JSON file
    with open(log_file, "w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)

    print(f"[LOG SAVED] {record['timestamp']}")


# ==================================================
# YOLO INITIALIZATION
# ==================================================

print("[INFO] Loading YOLO11n...")

model = YOLO("yolo11n.pt")


# ==================================================
# PEOPLE COUNTER INITIALIZATION
# ==================================================

print("[INFO] Initializing people counter...")

counter = LineCounter(
    line_position=0.50,
    dead_zone_ratio=0.03,
    max_missing_frames=60
)


# ==================================================
# RESTORE PREVIOUS DAILY COUNTS
# ==================================================

current_time = get_local_datetime()

counter.people_in, counter.people_out = load_daily_counts(
    current_time
)

print("[INFO] Daily counts initialized.")

print("People IN :", counter.people_in)
print("People OUT:", counter.people_out)
print("Net Count :", counter.net_count)


# ==================================================
# ESP32 CONNECTION
# ==================================================

print("[INFO] Connecting to ESP32...")

cap = cv2.VideoCapture(STREAM_URL)

if not cap.isOpened():

    print("[ERROR] Unable to connect to ESP32")
    exit()

print("[SUCCESS] Camera connected!")
print("[INFO] People counting started")


# ==================================================
# INITIAL SNAPSHOT
# ==================================================

save_snapshot(counter)

last_snapshot_time = time.monotonic()
active_date = get_local_datetime().date()


# ==================================================
# FPS VARIABLES
# ==================================================

frame_count = 0
start_time = time.time()
fps = 0


# ==================================================
# MAIN PROCESSING LOOP
# ==================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:

            print("[WARNING] Frame not received")
            continue

        # Check for a new calendar day
        current_time = get_local_datetime()

        if current_time.date() != active_date:

            print("[INFO] New day detected. Resetting daily counts.")

            counter.people_in = 0
            counter.people_out = 0

            active_date = current_time.date()

            save_snapshot(counter)

            last_snapshot_time = time.monotonic()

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

        # ==========================================
        # SAVE SNAPSHOT EVERY 5 MINUTES
        # ==========================================

        if time.monotonic() - last_snapshot_time >= LOG_INTERVAL_SECONDS:

            save_snapshot(counter)

            last_snapshot_time = time.monotonic()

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


# ==================================================
# CLEAN SHUTDOWN
# ==================================================

finally:

    print("\n[INFO] Saving final snapshot...")

    save_snapshot(counter)

    print("\n========== FINAL COUNT ==========")
    print("People IN :", counter.people_in)
    print("People OUT:", counter.people_out)
    print("Net Count :", counter.net_count)
    print("=================================")

    cap.release()
    cv2.destroyAllWindows()
