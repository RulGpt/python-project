
import cv2
import time

# Replace this with your actual ESP32 MJPEG stream URL
STREAM_URL = "http://192.168.1.39:81/stream"

def main():

    print("[INFO] Connecting to ESP32 camera...")

    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("[ERROR] Unable to connect to ESP32 stream")
        return

    print("[SUCCESS] Camera connected!")
    print("[INFO] Press Q to exit")

    frame_count = 0
    start_time = time.time()
    fps = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            print("[WARNING] Frame not received")
            time.sleep(0.1)
            continue

        frame_count += 1

        elapsed = time.time() - start_time

        if elapsed >= 1:
            fps = frame_count / elapsed
            frame_count = 0
            start_time = time.time()

        # Display FPS
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("ESP32 Live Camera Feed", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
