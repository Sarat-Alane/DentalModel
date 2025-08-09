import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
import time

# Streamlit Page Configuration
st.set_page_config(
    page_title="Dental Disease Detection System",
    page_icon="🦷",
    layout="wide"
)

# Custom CSS styling
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .stAlert { padding: 1rem; margin: 1rem 0; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model(model_path):
    """Load and cache the YOLOv8 model"""
    try:
        model = YOLO(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def detect_disease(model, image):
    """Run YOLOv8 detection on the image"""
    try:
        results = model(image)
        return results
    except Exception as e:
        st.error(f"Detection error: {str(e)}")
        return None

def draw_boxes(image, results):
    """Draw bounding boxes with class labels on the image"""
    img = image.convert('RGB')
    draw = ImageDraw.Draw(img)

    # Define custom color mapping for each class
    colors = {
        'Ulcer': '#FF0000',
        'calculus': '#00FFFF',
        'caries': '#00FF00',
        'gingivitis': '#0000FF',
        'hypodontia': '#FF00FF',
        'tooth_discoloration': '#FFA500'
    }

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            label = result.names[class_id]
            color = colors.get(label, '#00FF00')  # fallback color

            # Draw box and label
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=2)
            text = f"{label}: {confidence:.2f}"
            text_size = draw.textbbox((x1, y1), text)
            draw.rectangle(
                [text_size[0], text_size[1]-2, text_size[2], text_size[3]+2],
                fill=color
            )
            draw.text((x1, y1-2), text, fill="#FFFFFF")

    return np.array(img)

def main():
    st.sidebar.title("Settings")
    confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

    st.title("🦷 Dental Disease Detection System")
    st.markdown("""
        Upload a clear image of the oral cavity. This AI system will detect:
        - Ulcer
        - calculus
        - caries
        - gingivitis
        - hypodontia
        - tooth discoloration
    """)

    # Load trained model
    model_path = "runs/detect/train/weights/best.pt"
    model = load_model(model_path)

    if model is None:
        return

    uploaded_file = st.file_uploader(
        "Upload an oral cavity image (JPG, PNG, JPEG)",
        type=["jpg", "jpeg", "png"]
    )

    col1, col2 = st.columns(2)

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)
            col1.image(image, caption="Uploaded Image", use_container_width=True)

            if st.button("Detect Diseases", type="primary"):
                with st.spinner("Analyzing..."):
                    start_time = time.time()
                    results = detect_disease(model, image)
                    duration = time.time() - start_time

                    if results:
                        output_image = draw_boxes(image, results)

                        st.markdown("""<hr><h4>Results</h4>""", unsafe_allow_html=True)

                        col1, col2 = st.columns(2)
                        col1.image(image, caption="Original", use_container_width=True)
                        col2.image(output_image, caption="Detection", use_container_width=True)

                        st.success(f"Completed in {duration:.2f} seconds")

                        st.subheader("Detection Summary")
                        for result in results:
                            for box in result.boxes:
                                class_id = int(box.cls[0])
                                confidence = float(box.conf[0])
                                if confidence >= confidence_threshold:
                                    label = result.names[class_id]
                                    st.info(f"Detected {label} with {confidence:.2%} confidence")

        except Exception as e:
            st.error(f"Failed to process image: {str(e)}")

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center'>
            <p>Developed by IIoT Engineers | © 2025</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
