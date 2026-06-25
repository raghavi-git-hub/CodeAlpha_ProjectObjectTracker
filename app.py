import cv2
from ultralytics import YOLO

# 1. Load the pre-trained YOLOv8 model (the 'n' stands for nano, which is fast)
model = YOLO('yolov8n.pt') 

# 2. Set up real-time video input (0 is your default webcam)
cap = cv2.VideoCapture(0) 

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Ignoring empty camera frame.")
        break

    # 3 & 4. Process frame, detect objects, and apply tracking
    # persist=True tells the model to remember objects across frames (the SORT requirement)
    results = model.track(frame, persist=True, tracker="botsort.yaml")

    # 5. Display the output with labels and tracking IDs
    annotated_frame = results[0].plot()

    # Show the window
    cv2.imshow("Real-Time Tracking", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()