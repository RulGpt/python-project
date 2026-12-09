
class LineCounter:

    def __init__(
        self,
        line_position=0.50,
        dead_zone_ratio=0.03,
        max_missing_frames=60
    ):
        self.line_position = line_position
        self.dead_zone_ratio = dead_zone_ratio
        self.max_missing_frames = max_missing_frames

        self.people_in = 0
        self.people_out = 0

        self.frame_number = 0

        # Tracking ID -> last stable side and last seen frame
        self.track_history = {}

    def update(self, tracks, frame_width):

        self.frame_number += 1

        line_x = int(frame_width * self.line_position)
        dead_zone = int(frame_width * self.dead_zone_ratio)

        left_boundary = line_x - dead_zone
        right_boundary = line_x + dead_zone

        events = []

        for track_id, center_x in tracks:

            track_id = int(track_id)

            # Determine which side the person occupies
            if center_x < left_boundary:
                current_side = "LEFT"

            elif center_x > right_boundary:
                current_side = "RIGHT"

            else:
                current_side = None

            # Initialize track history
            if track_id not in self.track_history:

                self.track_history[track_id] = {
                    "last_side": current_side,
                    "last_seen": self.frame_number
                }

                continue

            track = self.track_history[track_id]

            previous_side = track["last_side"]

            track["last_seen"] = self.frame_number

            # Ignore detections inside the dead zone
            if current_side is None:
                continue

            # First stable position
            if previous_side is None:
                track["last_side"] = current_side
                continue

            # LEFT -> RIGHT = IN
            if previous_side == "LEFT" and current_side == "RIGHT":

                self.people_in += 1

                events.append({
                    "track_id": track_id,
                    "direction": "IN",
                    "count": self.people_in
                })

                print(
                    f"[IN] Person ID {track_id} | "
                    f"Total IN: {self.people_in}"
                )

            # RIGHT -> LEFT = OUT
            elif previous_side == "RIGHT" and current_side == "LEFT":

                self.people_out += 1

                events.append({
                    "track_id": track_id,
                    "direction": "OUT",
                    "count": self.people_out
                })

                print(
                    f"[OUT] Person ID {track_id} | "
                    f"Total OUT: {self.people_out}"
                )

            # Update last stable position
            track["last_side"] = current_side

        # Remove stale tracking IDs
        stale_ids = [
            track_id
            for track_id, data in self.track_history.items()
            if self.frame_number - data["last_seen"]
            > self.max_missing_frames
        ]

        for track_id in stale_ids:
            del self.track_history[track_id]

        return events

    @property
    def net_count(self):
        return self.people_in - self.people_out

    def draw(self, frame):

        height, width = frame.shape[:2]

        line_x = int(width * self.line_position)
        dead_zone = int(width * self.dead_zone_ratio)

        left_boundary = line_x - dead_zone
        right_boundary = line_x + dead_zone

        # Draw dead zone
        overlay = frame.copy()

        import cv2

        cv2.rectangle(
            overlay,
            (left_boundary, 0),
            (right_boundary, height),
            (0, 165, 255),
            -1
        )

        cv2.addWeighted(
            overlay, 0.15,
            frame, 0.85,
            0, frame
        )

        # Draw virtual counting line
        cv2.line(
            frame,
            (line_x, 0),
            (line_x, height),
            (0, 255, 0),
            2
        )

        # Draw directional counts
        cv2.putText(
            frame,
            f"IN: {self.people_in}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"OUT: {self.people_out}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            f"NET: {self.net_count}",
            (20, 105),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        return frame
