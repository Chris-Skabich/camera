#  Wisenet QNV-7080R Medical Imaging Diagnosis Agent

An AI-assisted medical imaging analysis application that combines a **Hanwha Wisenet QNV-7080R** IP camera's live RTSP stream with an **Agno** diagnostic agent powered by **Google Gemini (`gemini-2.5-pro`)** and **DuckDuckGo** medical literature search, wrapped in a **Streamlit** web interface.

>  **Medical Disclaimer:** This project is strictly for **educational, prototyping, and development purposes**. It is not a medical device and must not be used for clinical diagnosis or treatment decisions. All findings should be reviewed by a qualified healthcare professional.

---

##  Features

- **Live RTSP Camera Integration:** Streams directly from a Hanwha Wisenet QNV-7080R over TCP with FFmpeg buffering disabled for near-zero latency.
- **Flicker-Free Streamlit Live View:** Uses `@st.fragment(run_every=...)` with base64-encoded JPEG previews so the live camera feed updates continuously (~5–15 FPS) without freezing UI buttons or triggering media-cache flicker.
- **4-Angle Orientation Control:** Rotate the live feed and captured frames across `0°`, `90°`, `180°`, and `270°` for landscape or portrait scans.
- **Dual Image Sources:** Capture high-resolution frames directly from the live camera feed **or** upload static scan files (`JPG`, `JPEG`, `PNG`).
- **Structured Radiological Analysis:** Generates a 5-part clinical-style breakdown:
  1. **Image Type & Region** (modality, anatomical region, image quality)
  2. **Key Findings** (systematic observations, abnormalities, severity rating)
  3. **Diagnostic Assessment** (primary diagnosis, confidence level, differentials)
  4. **Patient-Friendly Explanation** (plain-language summary)
  5. **Research Context** (live web search via DuckDuckGo for guidelines and references)

---

##  Architecture & How It Works

```text
Hanwha Wisenet QNV-7080R (RTSP/TCP)
        │
        ▼
LatestFrameStream (Background Thread)
  • Drains OpenCV/FFmpeg buffer continuously (CAP_PROP_BUFFERSIZE=1)
  • Cached via @st.cache_resource so Streamlit reruns never drop the stream
        │
        ├──► Live Preview (@st.fragment)
        │      • Resizes & encodes lightweight base64 JPEG (~5–15 FPS)
        │      • Renders in-place inside st.empty() with zero flicker
        │
        └──► Full-Res Snapshot ("Capture Frame for Analysis")
               • Locks full-res RGB frame into st.session_state
               • Caps longest side at 1280px (LANCZOS) to preserve detail
                       │
                       ▼
        Agno Agent (Gemini 2.5 Pro + DuckDuckGoTools)
               • Analyzes image + searches recent medical guidelines
               • Streams structured Markdown report to Streamlit UI
```

### Why These Design Choices Matter

1.  **Background RTSP Reader (`LatestFrameStream`):** OpenCV buffers incoming RTSP frames by default, causing multi-second lag. Running a daemon thread that constantly grabs the newest frame ensures the preview and snapshot are always real-time.

2.  **Base64 Preview in `@st.fragment`:** Calling `st.image(bytes)` 10 times a second causes Streamlit's temporary `/media/` URLs to be evicted before the browser finishes loading them (resulting in broken image icons). Embedding a base64 `<img>` tag inside `preview_slot.markdown(...)` eliminates broken icons and keeps the rest of the page responsive.

3.  **1280px Analysis Cap:** Instead of downscaling scans to 500px (which blurs fine radiological details), captured frames are saved at up to `1280px` on the longest side before being passed to Gemini.

## Project Structure

```
camera/
├── .env                          # Environment variables (RTSP_URL, GOOGLE_API_KEY)
└── medical_imaging/
    ├── app.py                    # Main Streamlit app, RTSP streamer & Agno agent
    ├── requirements.txt          # Python dependencies
    └── README.md                 # Project documentation
```

## Setup & Installation

### 1\. Prerequisites

-   Python 3.10+

-   A **Google AI Studio API Key** ([get one here](https://aistudio.google.com/apikey?authuser=1))

-   A **Hanwha Wisenet QNV-7080R** (or any RTSP-compatible IP camera) on your local network

### 2\. Install Dependencies

From inside the `medical_imaging/` directory:

PowerShell

```powershell
pip install -r requirements.txt
```

*(Ensure Streamlit is `>= 1.37` so `@st.fragment(run_every=...)` is supported. Run `pip install --upgrade streamlit` if needed.)*

### 3\. Configure `.env`

Create or update the `.env` file in the parent (`camera/`) directory:

Code snippet

```unset
RTSP_URL=rtsp://username:password@<camera-ip>:554/profile2/media.smp
GOOGLE_API_KEY=your_google_ai_studio_api_key
```

> **Note:** Both `RTSP_URL` and `GOOGLE_API_KEY` are loaded automatically from `../.env` on startup, and can also be entered or overridden in the Streamlit sidebar.

### 4\. Run the Application

PowerShell

```powershell
streamlit run app.py
```

##  Usage Guide

1.  **Verify Configuration:** Open the left sidebar to confirm your Google API Key and Wisenet RTSP URL are loaded.

2.  **Choose Input Source:**

    -   ** Wisenet QNV-7080R Live Camera:** Adjust **Camera Orientation** (`0°`–`270°`) and **Preview Frame Rate** (`~5`, `~10`, or `~15 FPS`) in the sidebar. Point the camera at a scan on a monitor, tablet, or lightbox, then click **📸 Capture Frame for Analysis**.

    -   ** Upload Scan File:** Drag and drop any local `.jpg`, `.jpeg`, or `.png` medical image.

3.  **Run Analysis:** Click ** Analyze Medical Image**. The agent will evaluate the image, query DuckDuckGo for clinical references, and display the 5-section report below.

##  Hardware Scope & Limitations

The Hanwha Wisenet QNV-7080R is a **visible-light optical security camera**, not a radiological sensor:

-   **What works well today:**

    -   Digitizing existing X-rays, MRIs, CTs, or ultrasounds displayed on a monitor, tablet, or backlit film viewer.

    -   External/surface photography workflows (e.g., posture/ergonomics or general visual inspection, if the prompt is adapted away from radiology).

-   **What requires specialized hardware:**

    -   **Internal imaging** requires dedicated modalities (handheld USB ultrasound probes like Butterfly iQ/Clarius, or clinical X-ray/CT/MRI machines).

    -   **Close-up dermatology / ENT imaging** requires a macro lens, USB dermatoscope, or digital otoscope rather than a wide-angle security lens.

##  Attribution

-   Base medical imaging agent architecture adapted from [awesome-llm-apps (`ai_medical_imaging_agent`)](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/starter_ai_agents/ai_medical_imaging_agent).