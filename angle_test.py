from ultralytics import YOLO
from fall_detector import FallDetector
from config import FRAME_SKIP
import cv2
import math

model = YOLO("yolo11n-pose.pt")

# One detector per person
detectors = {}

cap = cv2.VideoCapture(0)

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Frame Skipping
    if frame_count % FRAME_SKIP != 0:
        continue

    results = model(frame, verbose=False)

    if results[0].keypoints is not None:
        print("Persons detected:", len(results[0].keypoints.xy))

    if (
        len(results) > 0
        and results[0].keypoints is not None
        and len(results[0].keypoints.xy) > 0
    ):

        print("Active detectors:", len(detectors))

        visible_ids = set()

        for person_id, kp in enumerate(results[0].keypoints.xy):

            visible_ids.add(person_id)

            # Create detector if new person
            if person_id not in detectors:
                detectors[person_id] = FallDetector()

            kp = kp.cpu().numpy()

            # Body height estimation
            all_y = kp[:, 1]

            body_height = max(all_y) - min(all_y)

            print(f"Person {person_id}: Body Height = {int(body_height)}")

            # -----------------------------
            # KEYPOINTS
            # -----------------------------
            left_shoulder = kp[5]
            right_shoulder = kp[6]

            left_hip = kp[11]
            right_hip = kp[12]

            # -----------------------------
            # CENTERS
            # -----------------------------
            shoulder_center = (
                (left_shoulder[0] + right_shoulder[0]) / 2,
                (left_shoulder[1] + right_shoulder[1]) / 2
            )

            hip_center = (
                (left_hip[0] + right_hip[0]) / 2,
                (left_hip[1] + right_hip[1]) / 2
            )

            # -----------------------------
            # HIP Y
            # -----------------------------
            hip_y = int(hip_center[1])

            # -----------------------------
            # FALL DETECTION
            # -----------------------------
            is_fall = detectors[person_id].update(hip_y)

            # -----------------------------
            # ANGLE
            # -----------------------------
            dx = hip_center[0] - shoulder_center[0]
            dy = hip_center[1] - shoulder_center[1]

            angle = abs(math.degrees(math.atan2(dy, dx)))

            # -----------------------------
            # DEBUG OUTPUT
            # -----------------------------
            print(f"Person {person_id}: Hip Y = {hip_y}")
            print(f"Person {person_id}: FALL STATUS = {is_fall}")

            if is_fall:
                print(f"⚠ FALL DETECTED FOR PERSON {person_id}")
                
        # Remove detectors for people no longer visible
        for detector_id in list(detectors.keys()):
            if detector_id not in visible_ids:
                del detectors[detector_id]

        # -----------------------------
        # VISUALIZATION
        # -----------------------------
        annotated = results[0].plot()

        cv2.imshow("Body Angle", annotated)

    else:
        cv2.imshow("Body Angle", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()