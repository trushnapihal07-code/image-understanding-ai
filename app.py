# file: app.py

import streamlit as st
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    BlipProcessor,
    BlipForConditionalGeneration
)

st.set_page_config(page_title="Image Understanding AI", layout="centered")

st.title("🧠 Image Understanding AI")
st.write("Upload an image and get what it is and what's inside it.")

@st.cache_resource
def load_models():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cls_processor = AutoImageProcessor.from_pretrained(
        "google/vit-base-patch16-224"
    )
    cls_model = AutoModelForImageClassification.from_pretrained(
        "google/vit-base-patch16-224"
    ).to(device)

    cap_processor = BlipProcessor.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    cap_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    ).to(device)

    return device, cls_processor, cls_model, cap_processor, cap_model


device, cls_processor, cls_model, cap_processor, cap_model = load_models()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing image..."):
        cls_inputs = cls_processor(image, return_tensors="pt").to(device)
        with torch.no_grad():
            cls_outputs = cls_model(**cls_inputs)
        cls_id = cls_outputs.logits.argmax(-1).item()
        label = cls_model.config.id2label[cls_id]

        cap_inputs = cap_processor(image, return_tensors="pt").to(device)
        with torch.no_grad():
            cap_ids = cap_model.generate(**cap_inputs, max_length=50)
        caption = cap_processor.decode(
            cap_ids[0], skip_special_tokens=True
        )

    st.subheader("🔍 Results")
    st.write(f"**Image Type:** {label}")
    st.write(f"**Description:** {caption}")
