import os
# Reduce RTSP latency before OpenCV initializes
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import cv2
from dotenv import load_dotenv

WINDOW_NAME = "Wisenet Camera Stream"

ORIENTATIONS = [
    ("0 deg (Landscape)", None),
    ("90 deg (Portrait)", cv2.ROTATE_90_CLOCKWISE),
    ("180 deg (Landscape Flipped)", cv2.ROTATE_180),
    ("270 deg (Portrait Flipped)", cv2.ROTATE_90_COUNTERCLOCKWISE),
]

load_dotenv()
rtsp_url = os.getenv("RTSP_URL")
if not rtsp_url:
    print("Error: RTSP_URL not found in .env file")
    exit()

cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Could not open video stream. Check the RTSP URL and credentials.")
    exit()

state = {"angle_idx": 0, "frame_w": 960}


def get_rotate_btn_rect(frame_w):
    btn_w, btn_h = 155, 36
    return (frame_w - btn_w - 15, 15, frame_w - 15, 15 + btn_h)


def on_mouse_click(event, x, y, flags, param):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    x1, y1, x2, y2 = get_rotate_btn_rect(state["frame_w"])
    if x1 <= x <= x2 and y1 <= y <= y2:
        state["angle_idx"] = (state["angle_idx"] + 1) % 4


cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Check connection or credentials.")
        break

    # Zoom out by resizing the frame to 50% of its original size
    height, width = frame.shape[:2]
    frame = cv2.resize(frame, (int(width * 0.5), int(height * 0.5)))

    # Apply the selected portrait/landscape rotation
    label, rot_code = ORIENTATIONS[state["angle_idx"]]
    if rot_code is not None:
        frame = cv2.rotate(frame, rot_code)

    state["frame_w"] = frame.shape[1]

    # Top-left status readout
    cv2.putText(
        frame,
        f"{label}  |  [R] Rotate  |  [Q] Quit",
        (15, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )

    # Top-right clickable Rotate button
    x1, y1, x2, y2 = get_rotate_btn_rect(state["frame_w"])
    cv2.rectangle(frame, (x1, y1), (x2, y2), (35, 35, 35), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 2)
    cv2.putText(frame, "ROTATE 90", (x1 + 22, y1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        break
    elif key == ord("r"):
        state["angle_idx"] = (state["angle_idx"] + 1) % 4

cap.release()
cv2.destroyAllWindows()