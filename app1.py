import streamlit as st
import cv2
from ultralytics import YOLO
from PIL import Image
import numpy as np

import sys
import streamlit as st

st.write("Python Version:", sys.version)
st.write("Python Executable:", sys.executable)

import cv2

st.write("OpenCV Version:", cv2.__version__)
st.set_page_config(
	page_title="YOLO Object Detection",
	page_icon="",
	layout="centered",
)

st.title("YOLO Object Detection")
st.write("Upload an image to detect objects using YOLOv8 Nano.")


@st.cache_resource
def load_model():
	return YOLO("yolov8n.pt")


model = load_model()

uploaded_file = st.file_uploader(
	"Upload an Image",
	type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
	image = Image.open(uploaded_file).convert("RGB")

	st.subheader("Original Image")
	st.image(image, use_container_width=True)

	image_array = np.array(image)

	if st.button("Detect Objects"):
		with st.spinner("Detecting objects..."):
			results = model.predict(
				source=image_array,
				imgsz=320,
				conf=0.25,
				device="cpu",
				max_det=20,
				verbose=False,
			)

			result = results[0]
			detected_image = result.plot()
			detected_image = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)

		st.subheader("Detection Results")
		st.image(detected_image, use_container_width=True)

		st.subheader("Detected Objects")
		object_counts = {}

		for box in result.boxes:
			class_id = int(box.cls[0])
			object_name = model.names[class_id]
			object_counts[object_name] = object_counts.get(object_name, 0) + 1

		st.metric("Total Objects", len(result.boxes))

		for name, count in object_counts.items():
			st.write(f"*{name}:* {count}")

		st.success("Object Detection Completed!")
