import cv2
import numpy as np

# IP camera URL (e.g., from DroidCam/IP Webcam)
camera_url = "http://192.168.165.223:8080/video"
cap = cv2.VideoCapture(camera_url)

# Define MobileNet-SSD classes
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant",
           "sheep", "sofa", "train", "tvmonitor"]

# Load MobileNet-SSD model
net = cv2.dnn.readNetFromCaffe(
    "/Users/sohamsupekar/Desktop/Gender-and-Age-Detection/MobileNetSSD_deploy.prototxt",
    "/Users/sohamsupekar/Desktop/Gender-and-Age-Detection/MobileNetSSD_deploy.caffemodel"
)


# Define ROI region (bottom center area of the frame)
def get_roi(frame):
    height, width = frame.shape[:2]
    top_left = (width // 3, int(height * 0.6))
    bottom_right = (2 * width // 3, height - 10)
    roi = frame[top_left[1]:bottom_right[1], top_left[0]:bottom_right[0]]
    return roi, top_left, bottom_right

# Detection threshold
CONF_THRESHOLD = 0.5
DANGER_CLASSES = {"car", "bus", "person", "bicycle", "motorbike"}

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read frame.")
        break

    frame = cv2.resize(frame, (640, 480))
    roi, tl, br = get_roi(frame)

    # Preprocess ROI for MobileNet-SSD
    blob = cv2.dnn.blobFromImage(roi, 0.007843, (roi.shape[1], roi.shape[0]), 127.5)
    net.setInput(blob)
    detections = net.forward()

    danger_detected = False

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > CONF_THRESHOLD:
            idx = int(detections[0, 0, i, 1])
            label = CLASSES[idx]

            if label in DANGER_CLASSES:
                # Get box coords and draw
                box = detections[0, 0, i, 3:7] * np.array([
                    roi.shape[1], roi.shape[0], roi.shape[1], roi.shape[0]])
                (startX, startY, endX, endY) = box.astype("int")

                cv2.rectangle(roi, (startX, startY), (endX, endY), (0, 0, 255), 2)
                cv2.putText(roi, f"{label}: {confidence:.2f}", 
                            (startX, max(startY - 10, 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                danger_detected = True

    # Highlight ROI based on detection
    cv2.rectangle(frame, tl, br, (0, 0, 255) if danger_detected else (0, 255, 0), 2)

    # Warning text
    if danger_detected:
        cv2.putText(frame, "BRAKE! Obstacle Ahead!", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Lane & Obstacle Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
