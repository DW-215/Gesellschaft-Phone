## Webcam Capture
import csv
from datetime import datetime
import time
import sys
import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from ultralytics import YOLO

# Initialize the camera
camera = None
captured_image = None
# Initialize the FPS counter
pTime = 0
t0 = time.monotonic()
# Number of faces to detect
NUM_FACE = 1
# Distraction score settings
LOG_INTERVAL_SECONDS = 1.0
SMOOTHING_TIME_SECONDS = 2.0
YAW_DEADBAND_DEGREES = 10.0
YAW_FULL_SCORE_DEGREES = 40.0
PITCH_DEADBAND_DEGREES = 10.0
PITCH_FULL_SCORE_DEGREES = 35.0
# phone detection model
model = YOLO("models/yolo26s.pt") # using a pretrained model from ultralytics
# model = YOLO("models/yolo26n.pt") # model for testing, smaller and faster but less accurate

# check for webcam devices
if sys.platform.startswith("win"):
    camera_backend = cv2.CAP_DSHOW
elif sys.platform == "darwin":
    camera_backend = cv2.CAP_AVFOUNDATION
else:
    camera_backend = cv2.CAP_ANY

for index in range(5):
    candidate = cv2.VideoCapture(index, camera_backend)
    if candidate.isOpened():
        response, candidate_frame = candidate.read()
        if response and candidate_frame is not None and candidate_frame.size:
            camera, captured_image = candidate, candidate_frame
            print(f'Using camera index {index}')
            break
    candidate.release()
if camera is None:
    raise IOError('Could not open webcam')

# Get the frame width and height
frame_height, frame_width = captured_image.shape[:2]

# Initialize the drawing utils
mpDraw = vision.drawing_utils
mpFaceMesh = vision.FaceLandmarksConnections  # holds the connection lists
drawSpec = mpDraw.DrawingSpec(thickness=1, circle_radius=1)

landmarker = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path="models/face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,   # has to be video
        num_faces=NUM_FACE,   # same value as used above
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=True,                  # for eyes
        output_facial_transformation_matrixes=True,     # headpose
    )
)

# check for face landmarker
if not landmarker:
    raise IOError('Could not open face landmarker')

if not model:
    raise IOError('Could not open YOLO model')

def clamp(value, lower=0.0, upper=1.0):
    return max(lower, min(upper, value))


def calculate_distraction_score(yaw, pitch, phone_detected):
    yaw_deviation = clamp(
        (abs(yaw) - YAW_DEADBAND_DEGREES)
        / (YAW_FULL_SCORE_DEGREES - YAW_DEADBAND_DEGREES)
    )
    pitch_deviation = clamp(
        (abs(pitch) - PITCH_DEADBAND_DEGREES)
        / (PITCH_FULL_SCORE_DEGREES - PITCH_DEADBAND_DEGREES)
    )
    head_deviation = max(yaw_deviation, pitch_deviation)
    score = max(100 * head_deviation, 100 if phone_detected else 0)
    return head_deviation, score


log_path = f"distraction_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
log_fields = [
    "timestamp",
    "elapsed_seconds",
    "face_detected",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "phone_detected",
    "phone_confidence",
    "head_deviation",
    "score_raw",
    "score_smoothed",
]
print(f"Writing distraction measurements to {log_path}")

with open(log_path, "w", newline="", encoding="utf-8") as log_file:
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    log_writer.writeheader()
    next_log_time = time.monotonic()
    smoothed_score = None
    last_score_time = None

    try:
        while True:
            # Read the next webcam frame.
            response, captured_image = camera.read()
            if not response or captured_image is None:
                break

            # Detect facial landmarks and estimate the head pose.
            img_rgb = cv2.cvtColor(captured_image, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

            ts_ms = int((time.monotonic() - t0) * 1000)
            face_result = landmarker.detect_for_video(mp_img, ts_ms)
            face_detected = bool(face_result.face_landmarks)
            yaw = pitch = roll = None

            if face_detected:
                for faceLms in face_result.face_landmarks:
                    mpDraw.draw_landmarks(
                        captured_image,
                        faceLms,
                        mpFaceMesh.FACE_LANDMARKS_TESSELATION,
                        drawSpec,
                        drawSpec,
                    )

                    ih, iw, _ = captured_image.shape
                    for ID, lm in enumerate(faceLms):
                        x, y = int(lm.x * iw), int(lm.y * ih)
                        cv2.putText(
                            captured_image,
                            str(ID),
                            (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.3,
                            (0, 255, 0),
                            1,
                        )

            # Convert the face transformation matrix into head angles.
            if face_detected and face_result.facial_transformation_matrixes:
                matrix = face_result.facial_transformation_matrixes[0]
                rotation = matrix[:3, :3]
                pitch = math.degrees(
                    math.asin(max(-1.0, min(1.0, -rotation[2, 0])))
                )
                yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
                roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))

            # Detect phones and draw their bounding boxes.
            phone_detected = False
            phone_confidence = 0.0
            detection_results = model.predict(
                source=captured_image,
                classes=[67],
                conf=0.15,
            )
            for detection_result in detection_results:
                for box in detection_result.boxes:
                    confidence = float(box.conf[0].item())
                    phone_confidence = max(phone_confidence, confidence)
                    phone_detected = True
                    x1, y1, x2, y2 = box.xyxy[0]
                    cv2.rectangle(
                        captured_image,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )

            # Calculate the raw score and smooth it over time.
            head_deviation = raw_score = None
            if yaw is not None and pitch is not None:
                head_deviation, raw_score = calculate_distraction_score(
                    yaw, pitch, phone_detected
                )
                score_time = time.monotonic()
                if smoothed_score is None:
                    smoothed_score = raw_score
                else:
                    elapsed = score_time - last_score_time
                    smoothing = 1 - math.exp(-elapsed / SMOOTHING_TIME_SECONDS)
                    smoothed_score += smoothing * (raw_score - smoothed_score)
                last_score_time = score_time
            else:
                smoothed_score = None
                last_score_time = None

            # Display the score, head pose, and current FPS.
            pitch_text = f"{pitch:.1f}°" if pitch is not None else "N/A"
            yaw_text = f"{yaw:.1f}°" if yaw is not None else "N/A"
            roll_text = f"{roll:.1f}°" if roll is not None else "N/A"
            score_text = (
                f"{smoothed_score:.0f}/100"
                if smoothed_score is not None
                else "N/A"
            )
            cv2.putText(captured_image, f"Distraction: {score_text}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(captured_image, f"Pitch: {pitch_text}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(captured_image, f"Yaw: {yaw_text}", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.putText(captured_image, f"Roll: {roll_text}", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

            cTime = time.time()
            fps = 1 / (cTime - pTime) if pTime else 0
            pTime = cTime
            cv2.putText(captured_image, f"FPS:{int(fps)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Write one CSV sample per second.
            now = time.monotonic()
            if now >= next_log_time:
                log_writer.writerow({
                    "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "elapsed_seconds": f"{now - t0:.2f}",
                    "face_detected": int(face_detected),
                    "yaw_deg": f"{yaw:.2f}" if yaw is not None else "",
                    "pitch_deg": f"{pitch:.2f}" if pitch is not None else "",
                    "roll_deg": f"{roll:.2f}" if roll is not None else "",
                    "phone_detected": int(phone_detected),
                    "phone_confidence": f"{phone_confidence:.3f}",
                    "head_deviation": f"{head_deviation:.3f}" if head_deviation is not None else "",
                    "score_raw": f"{raw_score:.1f}" if raw_score is not None else "",
                    "score_smoothed": f"{smoothed_score:.1f}" if smoothed_score is not None else "",
                })
                log_file.flush()
                next_log_time = now + LOG_INTERVAL_SECONDS

            # Show the frame and quit when "q" is pressed.
            cv2.imshow("Camera", captured_image)
            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()
