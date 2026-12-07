import cv2
import time
from ultralytics import YOLO

model = YOLO("best.pt")
classNames = model.names


def detect_signs(frame, last_label=None, last_alert_time=0):
    results = model(frame, verbose=False)
    detected_label = None
    current_time = time.time()

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = float(box.conf[0])
            cls = int(box.cls[0])
            label = classNames.get(cls, "Unknown")

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(
                frame,
                f"{label} {confidence:.2f}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            if confidence > 0.8 and (
                label != last_label or current_time - last_alert_time > 5
            ):
                detected_label = label
                last_alert_time = current_time

    if detected_label:
        last_label = detected_label

    return frame, last_label, last_alert_time


def run_webcam(camera_index=0, frame_skip=5):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam.")

    last_label = None
    last_alert_time = 0
    frame_counter = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_counter += 1
            if frame_counter % frame_skip == 0:
                frame, last_label, last_alert_time = detect_signs(
                    frame, last_label, last_alert_time
                )

            cv2.imshow("Traffic Sign Detection", frame)

            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam()