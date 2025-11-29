
import cv2
import numpy as np
import time

class ObjectDetector:
    def __init__(self, model_path="yolov3.weights", config_path="yolov3.cfg", classes_path="coco.names", confidence_threshold=0.5, nms_threshold=0.4):
        self.net = cv2.dnn.readNet(model_path, config_path)
        self.classes = []
        with open(classes_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        self.layer_names = self.net.getLayerNames()
        self.output_layers = [self.layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
        self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold

    def detect_objects(self, frame):
        height, width, channels = frame.shape

        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        class_ids = []
        confidences = []
        boxes = []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > self.confidence_threshold:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)

                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)

                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)
        objects = []
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(self.classes[class_ids[i]])
                confidence = str(round(confidences[i], 2))
                color = self.colors[class_ids[i]]
                objects.append({"label": label, "box": (x, y, w, h), "confidence": confidence})
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label + " " + confidence, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return frame, objects

def simulate_video_stream():
    # Create a blank frame (black image)
    width, height = 640, 480
    frame = np.zeros((height, width, 3), dtype=np.uint8)

    # Simulate a car moving across the frame
    car_x = 50
    car_y = 300
    car_width = 50
    car_height = 30
    cv2.rectangle(frame, (car_x, car_y), (car_x + car_width, car_y + car_height), (0, 0, 255), -1) # Blue car

    # Simulate a pedestrian crossing the street
    pedestrian_x = 400
    pedestrian_y = 200
    pedestrian_size = 20
    cv2.circle(frame, (pedestrian_x, pedestrian_y), pedestrian_size, (0, 255, 0), -1) # Green pedestrian

    return frame

def main():
    # Load pre-trained model (replace with your actual paths)
    # For demonstration, we are using dummy paths, replace with actual paths for YOLO files
    object_detector = ObjectDetector(model_path="yolov3.weights", config_path="yolov3.cfg", classes_path="coco.names")

    # Simulate a video stream (replace with your video capture)
    # cap = cv2.VideoCapture("your_video.mp4") # Replace with your video file
    # if not cap.isOpened():
    #     print("Error opening video stream or file")

    start_time = time.time()
    frame_count = 0

    while True:
        # Simulate reading a frame
        frame = simulate_video_stream()
        frame_count += 1

        # if not ret:
        #     break # Break the loop

        frame, detected_objects = object_detector.detect_objects(frame)

        # Display the resulting frame
        cv2.imshow('Smart Intersection Guardian', frame)

        # Print detected objects
        # for obj in detected_objects:
        #     print(f"Detected: {obj['label']} at {obj['box']} with confidence {obj['confidence']}")

        # Press Q on keyboard to exit
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

        if frame_count > 100: # Simulate a short video for demonstration
            break

    # When everything done, release the video capture object
    # cap.release()

    # Closes all the frames
    cv2.destroyAllWindows()

    end_time = time.time()
    elapsed_time = end_time - start_time
    fps = frame_count / elapsed_time
    print(f"Average FPS: {fps}")

if __name__ == "__main__":
    main()