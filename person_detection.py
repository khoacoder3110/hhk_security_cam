
import cv2
from ultralytics import YOLO
from datetime import datetime

# Load YOLO model
model = YOLO("yolo11n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open camera!")
    exit()

print("HHK SECURITY CAMERA STARTED")
print("Press Q to quit")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera!")
        break

    # Detect objects
    results = model(frame, verbose=False)

    person_count = 0

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])

            # COCO class 0 = Person
            if class_id == 0:

                person_count += 1

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0]
                )

                confidence = float(box.conf[0])

                # Draw bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                # Display confidence
                label = f"PERSON {confidence:.2f}"

                cv2.putText(
                    frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    # Display person count
    cv2.putText(
        frame,
        f"PERSON COUNT: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # Display current time
    current_time = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cv2.putText(
        frame,
        current_time,
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "HHK SECURITY CAMERA - PERSON DETECTION",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
