import os
import time
import cv2
import pandas as pd
import gradio as gr
from ultralytics import YOLO

# ====================================
# Load Model (path-safe: works no matter where you launch from)
# ====================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")  # <-- update if your .pt lives elsewhere
model = YOLO(MODEL_PATH)


# ====================================
# Status logic
# ====================================
def get_status(total_objects):
    if total_objects == 0:
        return "Clear", "#10B981", "No damage detected"
    elif total_objects <= 2:
        return "Minor", "#F59E0B", "Light wear found"
    elif total_objects <= 5:
        return "Moderate", "#FB923C", "Multiple defects found"
    else:
        return "Severe", "#F43F5E", "Extensive damage found"


# ====================================
# Prediction Function
# ====================================
def predict(image, progress=gr.Progress()):

    progress(0.1, desc="Reading image...")
    start_time = time.time()

    results = model.predict(source=image, conf=0.25, verbose=False)

    progress(0.7, desc="Detecting damage...")
    inference_time = round(time.time() - start_time, 3)
    result = results[0]

    predicted_image = result.plot()
    predicted_image = cv2.cvtColor(predicted_image, cv2.COLOR_BGR2RGB)

    class_names = model.names
    detections = {}
    confidences = []

    for box in result.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        name = class_names[cls]
        detections[name] = detections.get(name, 0) + 1
        confidences.append(conf)

    if len(detections) == 0:
        summary = pd.DataFrame([["No Damage Found", 0]], columns=["Damage Type", "Count"])
        avg_conf = 0
        total_objects = 0
    else:
        summary = pd.DataFrame(list(detections.items()), columns=["Damage Type", "Count"])
        avg_conf = round(sum(confidences) / len(confidences), 3)
        total_objects = len(confidences)

    progress(1.0, desc="Done")

    status_label, status_color, status_note = get_status(total_objects)
    conf_pct = round(avg_conf * 100)
    ring_deg = round(conf_pct * 3.6)

    result_html = f"""
    <div class="result-card">
        <div class="ring" style="--ring-deg:{ring_deg}deg; --ring-color:{status_color};">
            <div class="ring-inner">
                <div class="ring-value">{conf_pct}%</div>
                <div class="ring-label">confidence</div>
            </div>
        </div>
        <div class="result-meta">
            <span class="chip" style="background:{status_color}1A; color:{status_color};">
                <span class="chip-dot" style="background:{status_color};"></span>{status_label}
            </span>
            <p class="result-note">{status_note}</p>
        </div>
    </div>
    """

    return (
        predicted_image,
        summary,
        total_objects,
        f"{inference_time}s",
        result_html
    )


# ====================================
# Theme — bright, clean, tech-startup
# ====================================
theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.indigo,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
).set(
    body_background_fill="#FAFAFC",
    background_fill_primary="#FFFFFF",
    background_fill_secondary="#F8F9FB",
    border_color_primary="#E5E7EB",
    block_background_fill="#FFFFFF",
    block_border_color="#E5E7EB",
    block_label_text_color="#64748B",
    block_title_text_color="#0F172A",
    body_text_color="#0F172A",
    body_text_color_subdued="#64748B",
    button_primary_background_fill="#4F46E5",
    button_primary_background_fill_hover="#4338CA",
    button_primary_text_color="#FFFFFF",
    input_background_fill="#F8F9FB",
    shadow_drop="0 1px 2px rgba(15,23,42,0.04)",
)

# ====================================
# CSS
# ====================================
css = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

.gradio-container {
    max-width: 1120px !important;
    margin: auto !important;
    background: #FAFAFC !important;
}

/* ---------- Top bar ---------- */
#topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 20px 4px 24px 4px;
}
#topbar .brand {
    display: flex;
    align-items: center;
    gap: 10px;
}
#topbar .logo-mark {
    width: 30px;
    height: 30px;
    border-radius: 8px;
    background: linear-gradient(135deg, #4F46E5, #818CF8);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 15px;
}
#topbar .brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 16px;
    color: #0F172A;
}
#topbar .beta-chip {
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    font-weight: 600;
    color: #4F46E5;
    background: #EEF2FF;
    padding: 3px 9px;
    border-radius: 20px;
    margin-left: 6px;
}

/* ---------- Hero ---------- */
#hero {
    padding: 8px 4px 32px 4px;
}
#hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 36px;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 8px 0;
    letter-spacing: -0.5px;
}
#hero p {
    font-family: 'Inter', sans-serif;
    color: #64748B;
    font-size: 15px;
}

/* ---------- Cards ---------- */
.card {
    border: 1px solid #E5E7EB !important;
    border-radius: 16px !important;
    background: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.04) !important;
    padding: 20px !important;
}
.card-label {
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    margin-bottom: 14px;
}

/* ---------- Confidence ring ---------- */
.result-card {
    display: flex;
    align-items: center;
    gap: 20px;
    padding: 6px 0;
}
.ring {
    width: 96px;
    height: 96px;
    border-radius: 50%;
    background: conic-gradient(var(--ring-color, #4F46E5) var(--ring-deg, 0deg), #EEF0F4 0deg);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.ring-inner {
    width: 74px;
    height: 74px;
    border-radius: 50%;
    background: #FFFFFF;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}
.ring-value {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 18px;
    color: #0F172A;
}
.ring-label {
    font-family: 'Inter', sans-serif;
    font-size: 9px;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}
.chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 20px;
}
.chip-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
}
.result-note {
    font-family: 'Inter', sans-serif;
    font-size: 13px;
    color: #64748B;
    margin: 8px 0 0 0;
}

/* ---------- Stat boxes ---------- */
.stat-row label span {
    font-family: 'Inter', sans-serif !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    color: #94A3B8 !important;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}
.stat-row input {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 20px !important;
    font-weight: 600 !important;
    color: #0F172A !important;
}

/* ---------- Buttons ---------- */
button {
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
}

/* ---------- Tabs ---------- */
.tab-nav button {
    font-family: 'Inter', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500;
    color: #64748B !important;
    border-radius: 8px !important;
}
.tab-nav button.selected {
    color: #4F46E5 !important;
    background: #EEF2FF !important;
}

/* ---------- Table ---------- */
table { border: 1px solid #E5E7EB !important; border-radius: 10px !important; }
thead { background: #F8F9FB !important; }

/* ---------- Footer ---------- */
#footer-note {
    text-align: center;
    color: #94A3B8;
    font-family: 'Inter', sans-serif;
    font-size: 12px;
    margin-top: 28px;
    padding: 18px 0;
}

footer { visibility: hidden; }
"""

# ====================================
# Interface
# ====================================
with gr.Blocks(theme=theme, css=css, title="Road Damage Scanner") as demo:

    gr.HTML("""
    <div id="topbar">
        <div class="brand">
            <div class="logo-mark">🛣️</div>
            <div class="brand-name">RoadScan</div>
            <div class="beta-chip">BETA</div>
        </div>
    </div>
    <div id="hero">
        <h1>Detect road damage in seconds</h1>
        <p>Upload a pavement photo and get an instant defect breakdown with confidence scoring.</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=5, elem_classes="card"):
            gr.HTML('<div class="card-label">Upload</div>')
            input_image = gr.Image(type="pil", label=None, show_label=False, height=320)
            detect_btn = gr.Button("Scan Image", variant="primary", size="lg")

        with gr.Column(scale=4, elem_classes="card"):
            gr.HTML('<div class="card-label">Result</div>')
            result_display = gr.HTML("""
            <div class="result-card">
                <div class="ring" style="--ring-deg:0deg; --ring-color:#CBD5E1;">
                    <div class="ring-inner">
                        <div class="ring-value">—</div>
                        <div class="ring-label">confidence</div>
                    </div>
                </div>
                <div class="result-meta">
                    <span class="chip" style="background:#F1F5F9; color:#94A3B8;">
                        <span class="chip-dot" style="background:#94A3B8;"></span>Waiting
                    </span>
                    <p class="result-note">Upload a photo to begin</p>
                </div>
            </div>
            """)
            with gr.Row(elem_classes="stat-row"):
                total_box = gr.Textbox(label="Defects Found", interactive=False)
                time_box = gr.Textbox(label="Scan Time", interactive=False)

    with gr.Column(elem_classes="card"):
        gr.HTML('<div class="card-label">Findings</div>')
        with gr.Tabs():
            with gr.Tab("Annotated Image"):
                output_image = gr.Image(label=None, show_label=False, height=420)
            with gr.Tab("Breakdown Table"):
                summary_table = gr.Dataframe(
                    headers=["Damage Type", "Count"],
                    interactive=False
                )

    detect_btn.click(
        fn=predict,
        inputs=input_image,
        outputs=[
            output_image,
            summary_table,
            total_box,
            time_box,
            result_display
        ]
    )

    gr.HTML('<div id="footer-note">YOLO11 · Ultralytics · Gradio — Developed by Ibrahim Ehab</div>')

demo.launch()
