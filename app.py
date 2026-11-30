import streamlit as st
from PIL import Image

from agent import run_agent, USING_REAL_MODEL, USING_REAL_GRADCAM
from src.report_generator import generate_report

st.set_page_config(page_title="BoneGuard AI", layout="wide")

st.title("🦴 BoneGuard AI – X-ray Intelligence")
st.write("Upload a bone X-ray image and the AI agent will analyze it.")

# Show whether we are using real or mock components
with st.sidebar:
    st.header("System status")
    st.write("Classifier:", "✅ Real model" if USING_REAL_MODEL else "🧪 Mock (demo)")
    st.write("Grad-CAM:", "✅ Real" if USING_REAL_GRADCAM else "🧪 Mock (demo)")

uploaded_file = st.file_uploader(
    "Choose an X-ray image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded X-ray")
        st.image(image, use_container_width=True)

    if st.button("Analyze", type="primary"):
        with st.spinner("Agent is working..."):
            outcome = run_agent(image)
        st.session_state["outcome"] = outcome

    outcome = st.session_state.get("outcome")

    if outcome is not None:
        with right:
            st.subheader("Result")
            status = outcome["status"]

            if status == "rejected":
                st.error(f"Image rejected: {outcome['message']}")
            elif status == "error":
                st.error(f"Error: {outcome['message']}")
            else:
                label = outcome["label"]
                if label == "Malignant":
                    st.error(f"Prediction: {label}")
                elif label == "Benign":
                    st.warning(f"Prediction: {label}")
                else:
                    st.success(f"Prediction: {label}")

                st.metric(
                    "Confidence",
                    f"{outcome['confidence']:.1%}",
                    outcome["confidence_level"],
                )

                if outcome["needs_human_review"]:
                    st.warning("⚠️ Human review required")

                st.write(outcome["message"])

                probs = outcome.get("probabilities")
                if probs:
                    st.bar_chart(probs)

        if outcome["gradcam_image"] is not None:
            st.subheader("Grad-CAM explanation")
            st.image(outcome["gradcam_image"], width=450)

        with st.expander("Agent decision trace"):
            for step in outcome["trace"]:
                st.write("•", step)

        report = generate_report(outcome)
        with st.expander("Full report", expanded=True):
            st.text(report)
        st.download_button(
            "Download report (.txt)",
            data=report,
            file_name="boneguard_report.txt",
        )