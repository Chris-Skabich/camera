import os

# Disable FFmpeg frame buffering before OpenCV initializes
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import base64
import time
import threading
from pathlib import Path
import cv2
from PIL import Image as PILImage
from dotenv import load_dotenv
import streamlit as st

from agno.agent import Agent
from agno.models.google import Gemini
from agno.run.agent import RunOutput
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.media import Image as AgnoImage

# Load RTSP_URL and GOOGLE_API_KEY from root .env if present
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(ENV_PATH)

st.set_page_config(page_title="Wisenet Medical Imaging Agent", page_icon="🩻", layout="wide")

ORIENTATIONS = {
    "0° (Landscape)": None,
    "90° (Portrait)": cv2.ROTATE_90_CLOCKWISE,
    "180° (Flipped)": cv2.ROTATE_180,
    "270° (Portrait Flipped)": cv2.ROTATE_90_COUNTERCLOCKWISE,
}

FPS_INTERVALS = {
    "~5 FPS (Low CPU)": 0.20,
    "~10 FPS (Balanced)": 0.10,
    "~15 FPS (Smooth)": 0.066,
}

ANALYSIS_QUERY = """
You are a highly skilled medical imaging expert with extensive knowledge in radiology and diagnostic imaging. Analyze the patient's medical image and structure your response as follows:

### 1. Image Type & Region
- Specify imaging modality (X-ray/MRI/CT/Ultrasound/etc.)
- Identify the patient's anatomical region and positioning
- Comment on image quality and technical adequacy (note if captured via external camera/screen)

### 2. Key Findings
- List primary observations systematically
- Note any abnormalities in the patient's imaging with precise descriptions
- Include measurements and densities where relevant
- Describe location, size, shape, and characteristics
- Rate severity: Normal/Mild/Moderate/Severe

### 3. Diagnostic Assessment
- Provide primary diagnosis with confidence level
- List differential diagnoses in order of likelihood
- Support each diagnosis with observed evidence from the patient's imaging
- Note any critical or urgent findings

### 4. Patient-Friendly Explanation
- Explain the findings in simple, clear language that the patient can understand
- Avoid medical jargon or provide clear definitions
- Include visual analogies if helpful
- Address common patient concerns related to these findings

### 5. Research Context
IMPORTANT: Use the DuckDuckGo search tool to:
- Find recent medical literature about similar cases
- Search for standard treatment protocols
- Provide a list of relevant medical links of them too
- Research any relevant technological advances
- Include 2-3 key references to support your analysis

Format your response using clear markdown headers and bullet points. Be concise yet thorough.
"""


class LatestFrameStream:
    """Continuously drains the QNV-7080R RTSP buffer in a background thread."""

    def __init__(self, rtsp_url: str):
        self.rtsp_url = rtsp_url
        self.cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.ret, self.frame = self.cap.read()
        self.running = True

        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _reader_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            with self.lock:
                self.ret = ret
                self.frame = frame

    def get_frame(self):
        with self.lock:
            if not self.ret or self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


@st.cache_resource
def get_camera_stream(rtsp_url: str):
    return LatestFrameStream(rtsp_url)


def apply_orientation(frame_bgr, orientation_label: str):
    rot_code = ORIENTATIONS[orientation_label]
    return cv2.rotate(frame_bgr, rot_code) if rot_code is not None else frame_bgr


def encode_preview_b64(frame_bgr, max_width: int = 960, quality: int = 75):
    """Lightweight resize + base64 JPEG encode for flicker-free live rendering."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


# --- Session State Initialization ---
if "GOOGLE_API_KEY" not in st.session_state:
    st.session_state.GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if "captured_pil" not in st.session_state:
    st.session_state.captured_pil = None

# --- Sidebar Configuration ---
with st.sidebar:
    st.title("ℹ️ Configuration")

    if not st.session_state.GOOGLE_API_KEY:
        api_key = st.text_input("Enter your Google API Key:", type="password")
        st.caption("Get your API key from [Google AI Studio](https://aistudio.google.com/apikey) 🔑")
        if api_key:
            st.session_state.GOOGLE_API_KEY = api_key
            st.success("API Key saved!")
            st.rerun()
    else:
        st.success("Google API Key configured")
        if st.button("🔄 Reset API Key"):
            st.session_state.GOOGLE_API_KEY = None
            st.rerun()

    st.divider()
    rtsp_url = st.text_input(
        "Wisenet QNV-7080R RTSP URL:",
        value=os.getenv("RTSP_URL", ""),
        type="password",
        help="Loaded automatically from your .env file if configured.",
    )
    orientation_label = st.selectbox("Camera Orientation:", list(ORIENTATIONS.keys()), index=0)
    live_enabled = st.toggle("Enable Auto-Refreshing Live View", value=True)
    fps_choice = st.selectbox("Preview Frame Rate:", list(FPS_INTERVALS.keys()), index=1)

    st.divider()
    st.info(
        "Combines your Hanwha Wisenet QNV-7080R live RTSP feed with Agno + Gemini "
        "for AI-assisted medical scan analysis."
    )
    st.warning(
        "⚠️ DISCLAIMER: For educational and development purposes only. "
        "All analyses must be reviewed by qualified healthcare professionals. "
        "Do not make medical decisions based solely on this analysis."
    )

medical_agent = (
    Agent(
        model=Gemini(id="gemini-3.8-flash", api_key=st.session_state.GOOGLE_API_KEY),
        tools=[DuckDuckGoTools()],
        markdown=True,
    )
    if st.session_state.GOOGLE_API_KEY
    else None
)

# --- Main Workspace ---
st.title("🩻 Medical Imaging Diagnosis Agent (QNV-7080R)")

if not medical_agent:
    st.warning("👈 Enter your Google API Key in the sidebar to activate the diagnostic agent.")

source_mode = st.radio(
    "Image Source:",
    ["📷 Wisenet QNV-7080R Live Camera", "📁 Upload Scan File"],
    horizontal=True,
)

target_image: PILImage.Image | None = None

if source_mode == "📷 Wisenet QNV-7080R Live Camera":
    if not rtsp_url:
        st.error("RTSP_URL not found. Add it to your .env file or paste it in the sidebar.")
    else:
        stream = get_camera_stream(rtsp_url)
        col_live, col_snap = st.columns(2)

        with col_live:
            st.subheader("Live Camera Feed")

            if st.button("📸 Capture Frame for Analysis", type="primary", width="stretch"):
                snap_bgr = stream.get_frame()
                if snap_bgr is not None:
                    snap_bgr = apply_orientation(snap_bgr, orientation_label)
                    snap_rgb = cv2.cvtColor(snap_bgr, cv2.COLOR_BGR2RGB)
                    st.session_state.captured_pil = PILImage.fromarray(snap_rgb)
                else:
                    st.warning("No frame received yet—check the RTSP connection.")

            preview_slot = st.empty()
            refresh_interval = FPS_INTERVALS[fps_choice] if live_enabled else None

            @st.fragment(run_every=refresh_interval)
            def render_live_preview():
                raw_bgr = stream.get_frame()
                if raw_bgr is None:
                    preview_slot.info("Connecting to QNV-7080R RTSP stream...")
                    return

                oriented_bgr = apply_orientation(raw_bgr, orientation_label)
                b64_img = encode_preview_b64(oriented_bgr)
                if b64_img is not None:
                    status = "LIVE" if live_enabled else "PAUSED"
                    preview_slot.markdown(
                        f"""
                        <div style="text-align:center;">
                            <img src="data:image/jpeg;base64,{b64_img}"
                                 style="width:100%; border-radius:6px;" />
                            <div style="font-size:0.85em; color:#888; margin-top:4px;">
                                QNV-7080R [{status}] — {orientation_label}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            render_live_preview()

        with col_snap:
            st.subheader("Captured Scan")
            if st.session_state.captured_pil is not None:
                st.image(
                    st.session_state.captured_pil,
                    caption="Locked Frame Ready for Diagnosis",
                    width="stretch",
                )
                target_image = st.session_state.captured_pil
            else:
                st.info("Point your QNV-7080R at a scan/monitor and click **Capture Frame for Analysis**.")

else:
    uploaded_file = st.file_uploader(
        "Upload Medical Image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG, PNG",
    )
    if uploaded_file is not None:
        target_image = PILImage.open(uploaded_file).convert("RGB")
        _, col_mid, _ = st.columns([1, 2, 1])
        with col_mid:
            st.image(target_image, caption="Uploaded Medical Image", width="stretch")

# --- Diagnostic Execution ---
if target_image is not None:
    st.divider()
    analyze_button = st.button(
        "🔍 Analyze Medical Image",
        type="primary",
        width="stretch",
        disabled=(medical_agent is None),
    )

    if analyze_button and medical_agent is not None:
        with st.spinner("🔄 Analyzing scan and searching medical literature..."):
            try:
                analysis_img = target_image.copy()
                analysis_img.thumbnail((1280, 1280), PILImage.Resampling.LANCZOS)

                temp_path = Path(__file__).resolve().parent / "temp_scan_capture.png"
                analysis_img.save(temp_path)

                agno_image = AgnoImage(filepath=str(temp_path))
                response: RunOutput = medical_agent.run(ANALYSIS_QUERY, images=[agno_image])

                st.markdown("### 📋 Analysis Results")
                st.markdown("---")
                st.markdown(response.content)
                st.markdown("---")
                st.caption(
                    "Note: This analysis is generated by AI for educational purposes and must be reviewed by "
                    "a qualified healthcare professional."
                )
            except Exception as e:
                st.error(f"Analysis error: {e}")