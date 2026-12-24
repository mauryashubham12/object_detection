from ultralytics import YOLO
from pathlib import Path


image_path = Path("venv\\input\\abc.jpg")
output_path = Path("output\\detected_image.jpg")


if not image_path.exists():
	raise FileNotFoundError("Input image not found!")


output_path.parent.mkdir(parents=True, exist_ok=True)


model = YOLO("yolov8n.pt")


results = model.predict(
	source=str(image_path),
	imgsz=320,
	conf=0.35,
	device="cpu",
	max_det=20,
	verbose=False
)


result = results[0]


result.save(filename=str(output_path))


print("\nDETECTED OBJECTS")
print("-------------------------")

for box in result.boxes:
	class_id = int(box.cls[0])
	confidence = float(box.conf[0])
	object_name = model.names[class_id]

	print(f"Object: {object_name}")
	print(f"Confidence: {confidence:.2f}")
	print("-------------------------")


print("\nObject Detection Completed!")
print("Output Image:", output_path)
