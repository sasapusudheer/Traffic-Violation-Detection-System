import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.image as mpimg
import pandas as pd
import os
from datetime import datetime
from inference_sdk import InferenceHTTPClient

# ======================================================
# CONFIG
# ======================================================
st.set_page_config(
    page_title="Traffic Violation Detection",
    page_icon="🚦",
    layout="wide"
)

DATA_LOG = "violation_logs.csv"

# ======================================================
# FRONTEND STYLING
# ======================================================
def set_background():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        color: white;
    }
    .glass {
        background: rgba(255,255,255,0.1);
        padding: 25px;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        backdrop-filter: blur(10px);
    }
    .title {
        font-size: 42px;
        font-weight: 800;
        color: #00eaff;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        color: #dcdcdc;
        margin-bottom: 30px;
    }
    .card {
        background: rgba(255,255,255,0.15);
        padding: 20px;
        border-radius: 14px;
        text-align: center;
    }
    .danger { color: #ff4b4b; }
    .safe { color: #00ff9c; }
    .warning { color: #ffcc00; }
    </style>
    """, unsafe_allow_html=True)

# ======================================================
# ROBOFLOW CLIENT
# ======================================================
CLIENT = InferenceHTTPClient(
    api_url="https://detect.roboflow.com",
    api_key="EZRRDT0bPs83rgIUMeGb"
)

model_1_id = "tvd-kp9qw/2"
model_2_id = "helmetdetectiondataset/2"

# ======================================================
# IOU & DUPLICATE REMOVAL
# ======================================================
def iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1, yi1 = max(x1, x2), max(y1, y2)
    xi2, yi2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union else 0

def remove_duplicate_detections(detections, threshold=0.7):
    filtered = []
    for obj in detections:
        keep = True
        for f in filtered:
            if iou(
                (obj['x'], obj['y'], obj['width'], obj['height']),
                (f['x'], f['y'], f['width'], f['height'])
            ) > threshold:
                keep = False
                break
        if keep:
            filtered.append(obj)
    return filtered

# ======================================================
# AUTO FINE GENERATION
# ======================================================
def calculate_fine(triple, no_helmet, mobile):
    fine = 0
    fine += triple * 1000      # ₹1000 per triple riding
    fine += no_helmet * 500    # ₹500 per no helmet
    fine += mobile * 1000      # ₹1000 per mobile usage
    return fine

# ======================================================
# SAVE LOGS FOR ANALYTICS
# ======================================================
def log_violation(timestamp, location, triple, no_helmet, mobile, fine):
    data = {
        "timestamp": timestamp,
        "date": timestamp.date(),
        "month": timestamp.strftime("%Y-%m"),
        "location": location,
        "triple_riding": triple,
        "no_helmet": no_helmet,
        "mobile_usage": mobile,
        "fine_amount": fine
    }

    df = pd.DataFrame([data])

    if os.path.exists(DATA_LOG):
        df.to_csv(DATA_LOG, mode="a", header=False, index=False)
    else:
        df.to_csv(DATA_LOG, index=False)

# ======================================================
# DETECTION FUNCTION
# ======================================================
def run_detection(image_path, output_dir, location):
    image = mpimg.imread(image_path)

    r1 = CLIENT.infer(image_path, model_id=model_1_id)
    r2 = CLIENT.infer(image_path, model_id=model_2_id)

    detections = r1.get("predictions", []) + r2.get("predictions", [])
    detections = [d for d in detections if d["confidence"] > 0.5]
    detections = remove_duplicate_detections(detections)

    for d in detections:
        label = d["class"].lower()
        if "without helmet" in label or "no helmet" in label:
            d["class"] = "no helmet"
        elif "with helmet" in label:
            d["class"] = "with helmet"

    triple = [d for d in detections if "triple" in d["class"].lower()]
    no_helmet = [d for d in detections if d["class"] == "no helmet"]
    mobile = [d for d in detections if "mobile" in d["class"].lower()]

    fine = calculate_fine(len(triple), len(no_helmet), len(mobile))
    timestamp = datetime.now()

    # LOG DATA
    log_violation(timestamp, location, len(triple), len(no_helmet), len(mobile), fine)

    # DRAW
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(image)

    for d in detections:
        x, y, w, h = d["x"], d["y"], d["width"], d["height"]
        x1, y1 = x - w/2, y - h/2
        color = "red" if d["class"] != "with helmet" else "green"
        rect = patches.Rectangle((x1, y1), w, h, linewidth=2, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        ax.text(x1, y1 - 5, d["class"], color=color,
                bbox=dict(facecolor="white", alpha=0.6))

    # LOCATION & TIMESTAMP OVERLAY
    overlay = f"📍 {location} | 🕒 {timestamp.strftime('%d-%m-%Y %H:%M:%S')}"
    plt.text(10, image.shape[0] - 20, overlay,
             bbox=dict(facecolor="white", alpha=0.8))

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, os.path.basename(image_path))
    plt.axis("off")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()

    return out_path, len(triple), len(no_helmet), len(mobile), fine

# ======================================================
# ANALYTICS DASHBOARD
# ======================================================
# ======================================================
# ADVANCED ANALYTICS DASHBOARD
# ======================================================
def analytics_dashboard():
    st.subheader("📊 Advanced Traffic Violation Analytics")

    if not os.path.exists(DATA_LOG):
        st.info("No analytics data available yet.")
        return

    df = pd.read_csv(DATA_LOG)
    df["date"] = pd.to_datetime(df["date"])

    # ---------------- FILTERS ----------------
    colf1, colf2 = st.columns(2)

    with colf1:
        start_date = st.date_input("📅 Start Date", df["date"].min().date())

    with colf2:
        end_date = st.date_input("📅 End Date", df["date"].max().date())

    filtered = df[
        (df["date"] >= pd.to_datetime(start_date)) &
        (df["date"] <= pd.to_datetime(end_date))
    ]

    # ---------------- KPI CARDS ----------------
    total_cases = len(filtered)
    total_fine = int(filtered["fine_amount"].sum())
    total_triple = filtered["triple_riding"].sum()
    total_helmet = filtered["no_helmet"].sum()
    total_mobile = filtered["mobile_usage"].sum()

    k1, k2, k3, k4, k5 = st.columns(5)

    k1.metric("🚨 Total Cases", total_cases)
    k2.metric("💰 Total Fine (₹)", total_fine)
    k3.metric("👥 Triple Riding", total_triple)
    k4.metric("🪖 No Helmet", total_helmet)
    k5.metric("📱 Mobile Usage", total_mobile)

    st.markdown("---")

    # ---------------- TRENDS ----------------
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Daily Fine Trend")
        daily = filtered.groupby("date")["fine_amount"].sum()
        st.line_chart(daily)

    with col2:
        st.markdown("### 📊 Monthly Fine Trend")
        monthly = filtered.groupby("month")["fine_amount"].sum()
        st.bar_chart(monthly)

    st.markdown("---")

    # ---------------- VIOLATION DISTRIBUTION ----------------
    st.markdown("### 🧩 Violation Distribution")

    violation_df = pd.DataFrame({
        "Violation": ["Triple Riding", "No Helmet", "Mobile Usage"],
        "Count": [total_triple, total_helmet, total_mobile]
    })

    st.bar_chart(violation_df.set_index("Violation"))

    # ---------------- LOCATION ANALYTICS ----------------
    st.markdown("### 📍 Location-wise Violations")

    location_stats = filtered.groupby("location")[
        ["triple_riding", "no_helmet", "mobile_usage", "fine_amount"]
    ].sum().sort_values("fine_amount", ascending=False)

    st.dataframe(location_stats, use_container_width=True)

    # ---------------- RAW DATA ----------------
    with st.expander("📄 View Raw Violation Logs"):
        st.dataframe(filtered, use_container_width=True)

    # ---------------- DOWNLOAD ----------------
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇ Download Filtered Analytics CSV",
        csv,
        "traffic_violation_analytics.csv",
        "text/csv"
    )


# ======================================================
# MAIN APP
# ======================================================
def main():
    set_background()

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.markdown('<div class="title">🚦 Traffic Rule Violation Detection System</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">AI-powered real-world traffic compliance monitoring</div>', unsafe_allow_html=True)

    location = st.text_input("📍 Enter Detection Location", "NH-44 Highway, Hyderabad")

    uploaded = st.file_uploader("📤 Upload Traffic Image", ["jpg", "png", "jpeg"])

    if uploaded:
        img_path = "uploaded.jpg"
        with open(img_path, "wb") as f:
            f.write(uploaded.getbuffer())

        st.image(img_path, caption="Uploaded Image", use_container_width=True)

        if st.button("🔍 Analyze Image"):
            with st.spinner("Running AI models..."):
                out, triple, no_helmet, mobile, fine = run_detection(
                    img_path, "output", location
                )

            st.success("Analysis Completed")
            st.image(out, caption="Detection Result", use_container_width=True)

            c1, c2, c3, c4 = st.columns(4)
            c1.markdown(f"<div class='card danger'>👥<br>Triple Riding<br><b>{triple}</b></div>", unsafe_allow_html=True)
            c2.markdown(f"<div class='card danger'>❌🪖<br>No Helmet<br><b>{no_helmet}</b></div>", unsafe_allow_html=True)
            c3.markdown(f"<div class='card danger'>📱<br>Mobile Use<br><b>{mobile}</b></div>", unsafe_allow_html=True)
            c4.markdown(f"<div class='card warning'>🧾<br>Total Fine<br><b>₹{fine}</b></div>", unsafe_allow_html=True)

    st.markdown("---")
    analytics_dashboard()

    st.markdown("""
    <center><small>
    Designed for Smart Cities & Traffic Police Departments.<br>
    Can be integrated with CCTV systems for real-time enforcement.
    </small></center>
    """, unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    main()