"""Hosted file review. Camera streams and credentials stay in the local bridge."""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import streamlit as st

from src.alerts import announcement, priority, voice_pcm, wav_bytes
from src.pipeline import SAMPLE, RoadGuard
from src.road_scene import NO_ROAD
from src.roi_severity import LEVELS, Calibration
from src.video_processor import NotRoad, log_frame, log_header, process_video

st.set_page_config(page_title="RoadGuard AI | Pothole detection", page_icon="🛣️", layout="wide")
REPO = "https://github.com/tuhindey7/RoadGuard_AI"
PHOTOS = ["jpg", "jpeg", "png", "webp"]
MOVIES = ["mp4", "mov", "avi", "mkv", "webm"]


@st.cache_resource(show_spinner="Preparing the two vision models…")
def engine():
    return RoadGuard()


def decode(raw):
    if len(raw) > 20_000_000:
        raise ValueError("Please choose a photo under 20 MB.")
    if not raw:
        raise ValueError("The image file is empty.")
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("Cannot read this image. Try a JPEG, PNG or WebP photo.")
    if frame.shape[0] * frame.shape[1] > 16_000_000:
        raise ValueError("Please reduce the photo to 16 megapixels or less.")
    return frame


def calibration_setup():
    st.subheader("Measure distance with your own camera")
    st.write(
        "Park on a flat, closed test area. Keep the camera fixed and level from side to side. "
        "Measure two points straight ahead from the ground directly under the camera. "
        "Place a marker at each point. Capture a full frame without cropping or zooming."
    )
    source = st.file_uploader("Road photo with both markers", type=PHOTOS, key="reference")
    if source is None:
        return
    frame = decode(source.getvalue())
    if engine().scene.inspect(frame) is None:
        raise NotRoad(NO_ROAD)
    h, w = frame.shape[:2]
    controls, preview = st.columns([1, 2])
    with controls:
        near = st.slider("Near marker row · teal", 0, h - 1, int(h * 0.84))
        near_m = st.number_input("Measured near distance (m)", 2.0, 59.0, 5.0, 0.5)
        far = st.slider("Far marker row · gold", 0, h - 1, int(h * 0.54))
        far_m = st.number_input("Measured far distance (m)", 3.0, 60.0, 20.0, 0.5)
    calibration = Calibration(w, h, near, near_m, far, far_m)
    with controls:
        if st.checkbox("Check a third measured marker"):
            check = st.slider("Third marker row · violet", far, near, (far + near) // 2)
            cv2.line(frame, (0, check), (w - 1, check), (205, 80, 190), max(2, w // 600))
            st.write(f"Estimated distance at the violet guide · {calibration.distance(check, w, h)} m")
    for row, color in [(near, (195, 229, 42)), (far, (32, 191, 251))]:
        cv2.line(frame, (0, row), (w - 1, row), color, max(2, w // 600))
    preview.image(
        frame, channels="BGR", caption=f"Align each guide with the base of its marker · {w} × {h}"
    )
    st.caption(
        "The two guides appear only during setup. Test a third known distance before use. "
        "Recalibrate if you change the mount, crop, zoom or resolution."
    )
    if st.checkbox("I measured both distances and aligned the guides"):
        st.download_button(
            "Download camera calibration",
            json.dumps(asdict(calibration), indent=2),
            "camera.json",
            "application/json",
            on_click="ignore",
            type="primary",
        )
        st.write("Load camera.json in the review panel or pass it to the local dashcam command.")


def display_image(result):
    holes = result.potholes
    view, details = st.columns([2, 1])
    view.image(result.image, channels="BGR", width="stretch")
    with details:
        if holes:
            top = max(holes, key=priority)
            st.subheader(f"{len(holes)} pothole{'s' if len(holes) != 1 else ''} detected")
            st.write(announcement(top))
            st.audio(wav_bytes(voice_pcm(top)), format="audio/wav")
            counts = {level: sum(p.severity == level for p in holes) for level in LEVELS}
            for level, count in reversed(list(counts.items())):
                if count:
                    st.markdown(f"**{level.capitalize()}** &nbsp; {count}")
        else:
            st.success("Road recognized. No potholes detected.")
        st.download_button(
            "Download photo",
            cv2.imencode(".png", result.image)[1].tobytes(),
            "roadguard.png",
            "image/png",
            on_click="ignore",
        )
        if holes:
            out, writer = log_header()
            log_frame(writer, 0, 0, holes)
            st.download_button(
                "Download detections", out.getvalue(), "potholes.csv", "text/csv", on_click="ignore"
            )
    if holes:
        data = [
            {
                "Size": p.severity,
                **({"Lane": p.lane} if p.lane else {}),
                **({"Estimate (m)": p.meters} if p.meters else {}),
                "Square (px)": str(p.box),
            }
            for p in holes
        ]
        with st.expander("Pothole details"):
            st.dataframe(data, hide_index=True, width="stretch")


def video_review(upload, calibration, voice):
    bar = st.progress(0, text="Checking the road…")

    def update(done, total):
        bar.progress(min(1.0, done / max(total, 1)), text=f"Checking frame {done} of {total or '?'}")

    try:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "upload.video"
            path.write_bytes(upload.getbuffer())
            result = process_video(
                path, engine(), calibration, voice=voice, progress=update, max_frames=900
            )
    finally:
        bar.empty()
    st.video(result.video, format="video/mp4")
    if result.with_potholes:
        st.write(
            f"Potholes detected in **{result.with_potholes} of {result.frames}** frames. "
            f"**{result.warnings}** spoken warnings."
        )
    else:
        st.success("Road recognized. No potholes detected.")
    a, b = st.columns(2)
    a.download_button("Download video", result.video, "roadguard.mp4", "video/mp4", on_click="ignore")
    b.download_button("Download detections", result.log, "potholes.csv", "text/csv", on_click="ignore")


def review(mode):
    calibration = None
    with st.sidebar:
        st.subheader("Review settings")
        if mode == "Video":
            voice = st.toggle("Add spoken warnings", True)
            st.caption(
                "The export replaces the original soundtrack. A warning needs two matching frames."
            )
        else:
            zoom = st.toggle("Scan for smaller potholes", True, help="Run two extra zoomed views.")
        config = st.file_uploader("Camera calibration (optional)", type=["json"])
        if config:
            try:
                calibration = Calibration(**json.loads(config.getvalue()))
            except (ValueError, TypeError, UnicodeError):
                st.error("Invalid camera configuration. Use the Calibrate page to create camera.json.")
                st.stop()
            st.caption(
                f"Use only with this fixed camera at {calibration.width} × {calibration.height}."
            )
        else:
            st.caption("Distance is off. Use Calibrate to enable estimated metres for your camera.")
    sample = False
    if mode == "Photo":
        upload = st.file_uploader("Choose a road photo", type=PHOTOS)
        if upload is None:
            sample = st.button("Try Sample Road Photo", type="primary")
            if not sample:
                st.image(
                    str(SAMPLE),
                    caption="Sample · A rural road with no clear lane boundaries",
                    width=620,
                )
                return
    elif mode == "Video":
        st.caption(
            "Short clips up to 900 frames at 1080p. Every frame must show a road. "
            "Processing can take several minutes. Use the local bridge for a live feed."
        )
        upload = st.file_uploader("Choose a road video", type=MOVIES)
    else:
        upload = st.camera_input("Take a forward-facing road photo while parked")
    if not sample and (upload is None or not st.button("Check road", type="primary")):
        return
    if mode == "Video":
        video_review(upload, calibration, voice)
    else:
        frame = decode(SAMPLE.read_bytes() if sample else upload.getvalue())
        if sample:
            calibration = None
        if calibration and frame.shape[:2] != (calibration.height, calibration.width):
            st.warning("Resolution differs from calibration. Distance is off for this photo.")
        with st.spinner("Checking the road and locating potholes…"):
            result = engine().analyze(frame, calibration, zoom=zoom)
        if not result.road:
            raise NotRoad(NO_ROAD)
        display_image(result)
    st.caption(f"Detection engine · {engine().detector.backend}")


def main():
    st.markdown("**ROADGUARD AI** &nbsp; / &nbsp; POTHOLE DETECTION")
    st.title("Check the road ahead")
    st.write(
        "One square per pothole. Size is estimated from the image. "
        "Lane position appears only where both boundaries are clearly marked."
    )
    mode = st.radio(
        "Source",
        ["Photo", "Video", "Snapshot", "Dashcam", "Calibrate"],
        horizontal=True,
        label_visibility="collapsed",
    )
    with st.sidebar:
        st.caption("RESEARCH PROTOTYPE")
        st.markdown(
            "**Minor** · Small in the image  \n**Moderate** · Medium in the image  \n"
            "**Hazardous** · Large in the image"
        )
        st.caption(
            "Potholes can be missed. These labels cannot measure depth or certify a road is safe. "
            "Review while parked. Never rely on this app for driving decisions."
        )
        st.markdown(f"[Source and model results]({REPO})")
    if mode == "Dashcam":
        st.subheader("Connect a local camera")
        st.write(
            "Run the bridge on the computer connected to your camera and side display. "
            "The camera feed stays on that computer. Keep camera URLs and passwords out of this web app."
        )
        st.code("python dashcam.py --camera 0 --open", language="bash")
        st.write(
            "Open the local display, choose **Side panel only** if needed, then **Enable voice**. "
            "A short test warning plays. For estimates, download a measured setup from Calibrate."
        )
        st.code("python dashcam.py --camera 0 --calibration camera.json --open", language="bash")
        st.markdown(
            f"[Installation, network cameras and display integration]({REPO}/blob/main/docs/dashcam.md)"
        )
    elif mode == "Calibrate":
        calibration_setup()
    else:
        review(mode)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        logging.getLogger(__name__).exception("RoadGuard analysis failed")
        st.error(
            "Analysis could not finish. Check the model download and file format, then retry. "
            "No detection result was issued."
        )
