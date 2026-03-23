import gradio as gr
from huggingface_hub import InferenceClient
import os

# --- Configuration & Styling ---
# Using a premium theme and custom CSS for high-end Glassmorphic visuals
theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    block_background_fill="rgba(255, 255, 255, 0.4)",
    block_border_width="1px",
    block_border_color="rgba(255, 255, 255, 0.3)",
    button_primary_background_fill="linear-gradient(90deg, #3b82f6 0%, #8b5cf6 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg, #2563eb 0%, #7c3aed 100%)",
    button_primary_text_color="white",
    input_background_fill="rgba(255, 255, 255, 0.2)",
    input_border_color="rgba(255, 255, 255, 0.3)",
)

custom_css = """
body {
    background: linear-gradient(135deg, #1e293b 0%, #334155 50%, #1e293b 100%);
    background-attachment: fixed;
    min-height: 100vh;
    font-family: 'Outfit', sans-serif;
}
.gradio-container {
    background-color: rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(16px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(16px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.125) !important;
    border-radius: 24px !important;
    padding: 2rem !important;
    box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37) !important;
}
.main-header {
    text-align: center;
    padding: 3rem 0;
    background: rgba(255, 255, 255, 0.1) !important;
    backdrop-filter: blur(8px) !important;
    border-radius: 20px !important;
    border: 1px solid rgba(255, 255, 255, 0.2) !important;
    margin-bottom: 2.5rem;
    box-shadow: 0 4px 15px 0 rgba(0, 0, 0, 0.1) !important;
}
.main-header h1 {
    font-size: 3rem;
    margin: 0;
    font-weight: 900;
    background: linear-gradient(to right, #60a5fa, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-transform: uppercase;
    letter-spacing: 2px;
}
.main-header p {
    font-size: 1.2rem;
    color: #cbd5e1;
    margin-top: 0.8rem;
    font-weight: 400;
}
footer {
    display: none !important;
}
/* Glassmorphic Blocks */
.gr-box, .gr-form, .gr-padded {
    background: rgba(255, 255, 255, 0.08) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    border-radius: 16px !important;
    transition: all 0.3s ease !important;
}
.gr-box:hover {
    background: rgba(255, 255, 255, 0.12) !important;
    transform: translateY(-2px);
    box-shadow: 0 10px 20px rgba(0, 0, 0, 0.2) !important;
}
.gr-button-primary {
    border: none !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
}
.gr-input, .gr-text-input {
    color: white !important;
    placeholder-color: #94a3b8 !important;
}
"""

# --- Inference Clients ---
# We'll use Inference API for low overhead.
# For public spaces, you might want to use HF_TOKEN as an environment secret.
# For this demo, we can use the default public client (though it may be rate-limited)
client = InferenceClient()

# --- Functions ---

def summarize_text(text):
    if not text or len(text) < 50:
        return "Please enter a longer text to summarize (at least 50 characters)."
    try:
        response = client.text_generation(
            model="facebook/bart-large-cnn",
            prompt=f"Summarize this: {text}",
            max_new_tokens=150
        )
        return response
    except Exception as e:
        return f"Error: {str(e)}"

def analyze_sentiment(text):
    if not text:
        return "No text provided."
    try:
        # returns [{label, score}]
        result = client.post(
            json={"inputs": text},
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )
        # Process result
        import json
        res_data = json.loads(result.decode('utf-8'))
        label = res_data[0][0]['label']
        score = res_data[0][0]['score']
        emoji = "😊" if label == "POSITIVE" else "😔"
        return f"{emoji} {label} ({score:.2%})"
    except Exception as e:
        return f"Error: {str(e)}"

def generate_caption(image):
    if image is None:
        return "Please upload an image."
    try:
        # Convert image to bytes
        import io
        from PIL import Image
        buf = io.BytesIO()
        image.save(buf, format='JPEG')
        image_bytes = buf.getvalue()

        result = client.post(
            data=image_bytes,
            model="Salesforce/blip-image-captioning-base"
        )
        import json
        res_data = json.loads(result.decode('utf-8'))
        return res_data[0]['generated_text'].capitalize()
    except Exception as e:
        return f"Error: {str(e)}"

# --- UI Interface ---

with gr.Blocks() as demo:
    with gr.Column(elem_classes="main-header"):
        gr.Markdown("# 🚀 AI Hub: Multi-Tool Assistant")
        gr.Markdown("Transform text and images with State-of-the-Art Models")

    with gr.Tabs():
        # Tab 1: Summarization
        with gr.TabItem("📝 Text Summarizer", id=1):
            with gr.Row():
                with gr.Column(scale=2):
                    txt_input = gr.Textbox(
                        label="Source Text",
                        placeholder="Paste a long article or text here...",
                        lines=10
                    )
                    with gr.Row():
                        clr_btn = gr.Button("Clear", variant="secondary")
                        sum_btn = gr.Button("Summarize Magic ✨", variant="primary")
                with gr.Column(scale=1):
                    txt_output = gr.Textbox(
                        label="Summary Result",
                        info="AI generated summary",
                        interactive=False,
                        lines=12
                    )

        # Tab 2: Sentiment Analysis
        with gr.TabItem("🎭 Sentiment Analysis", id=2):
            with gr.Column():
                sent_input = gr.Textbox(
                    label="Expression",
                    placeholder="How do you feel today?",
                    lines=3
                )
                sent_btn = gr.Button("Analyze Tone 🔍", variant="primary")
                sent_output = gr.Label(label="Detected Sentiment")

        # Tab 3: Image Captioner
        with gr.TabItem("🖼️ Image Descriptor", id=3):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="pil", label="Upload an Image")
                    img_btn = gr.Button("Describe Image 📸", variant="primary")
                with gr.Column():
                    img_output = gr.Textbox(label="AI Description", interactive=False)

    # Event handlers
    sum_btn.click(summarize_text, inputs=txt_input, outputs=txt_output)
    clr_btn.click(lambda: (None, None), outputs=[txt_input, txt_output])
    sent_btn.click(analyze_sentiment, inputs=sent_input, outputs=sent_output)
    img_btn.click(generate_caption, inputs=img_input, outputs=img_output)

app = demo.app

if __name__ == "__main__":
    demo.launch(theme=theme, css=custom_css)
