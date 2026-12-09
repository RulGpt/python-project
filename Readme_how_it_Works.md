# How This Project Works

This project uses an ESP32 camera and a YOLO model to find and track people in a live video stream. One script also counts people who cross a line.

## What is in the project

- `test/1_stream_test.py` shows the live camera video and its frame rate.
- `test/2_detect_people.py` finds people in the video and draws boxes around them.
- `test/3_track_people.py` follows people across video frames and shows how many are currently tracked.
- `test/4_people_counter.py` tracks people and counts when they cross the line.
- `test/line_counter_4_a.py` contains the line-crossing counter used by the people counter script.
- `yolo11n.pt` is the YOLO model file used for person detection.

## How the people counter works

The camera sends a live video stream to the computer. YOLO looks for people in each frame, and ByteTrack gives each detected person a tracking ID. The counter checks each person's position against a vertical line in the middle of the video.

When a person moves from left to right, the **IN** count increases. When a person moves from right to left, the **OUT** count increases. The **NET** count is IN minus OUT. A small area around the line helps avoid counting a person more than once while they are crossing it.

## Before running

Install Python and the required packages:

```bash
pip install opencv-python torch ultralytics
```

Make sure the ESP32 camera is running and update the `STREAM_URL` in the script you want to use. The scripts currently use `http://192.168.1.39:81/stream`, which may not match your camera's address.

## Run a script

Run a command from the project folder:

```bash
python test/1_stream_test.py
```

Replace `1_stream_test.py` with `2_detect_people.py`, `3_track_people.py`, or `4_people_counter.py` to run another mode. Press **Q** in the video window to stop.

The detection script uses a GPU when one is available. The tracking and people-counting scripts are set to use the CPU.
