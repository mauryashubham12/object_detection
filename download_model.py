from ultralytics import YOLO

#load pre-trained Yolov8 model
model = YOLO("yolov8n.pt")

#Display confirmation
print("Yolov8n model downloaded successfully!")
print("Model Name:", model.model_name if hasattr(model, 'model_name') else  "YOLOv8n Nano")