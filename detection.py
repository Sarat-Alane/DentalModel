from ultralytics import YOLO

# Load pretrained YOLOv8 model
model = YOLO('yolov8s.pt')

# Train the model
model.train(
    data='dataset/data.yaml',
    epochs=100,          # adjust as needed
    imgsz=640,           # image size
    batch=8,             # adjust for your GPU/CPU
)

# Validate performance
metrics = model.val(data='dataset/data.yaml')
print(metrics)

# (Optional) Predict on test images and save visual results
model.predict(
    source='dataset/test/images',
    save=True
)
