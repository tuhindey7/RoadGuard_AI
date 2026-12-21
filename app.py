"""Hosted file review. Camera streams and credentials stay in the local bridge."""

import json
import logging
from dataclasses import asdict
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import streamlit as st

from src import ui
from src.alerts import announcement, priority, voice_pcm, wav_bytes
from src.annotations import PALETTE, annotate
from src.pipeline import SAMPLE, Pothole, RoadGuard
from src.road_scene import NO_ROAD
from src.roi_severity import Calibration
from src.video_processor import NotRoad, log_frame, log_header, process_video

st.set_page_config(page_title="RoadGuard AI | Pothole detection", page_icon="🛣️", layout="wide")
PHOTOS = ["jpg", "jpeg", "png", "webp"]
MOVIES = ["mp4", "mov", "avi", "mkv", "webm"]


def upload_limit(mb):
    return (
        {"max_upload_size": mb} if "max_upload_size" in signature(st.file_uploader).parameters else {}
    )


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
    st.subheader("Set your reference points")
    st.write(
        "Park on a flat, closed test area. Keep the camera fixed and level from side to side. "
        "Measure two points straight ahead from the ground directly under the camera. "
        "Place a marker at each point. Capture a full frame without cropping or zooming."
    )
    source = st.file_uploader(
        "Road photo with both markers", type=PHOTOS, key="reference", **upload_limit(20)
    )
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


def analyze_video(upload, calibration, voice):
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
    return result


def results_header(title, subtitle):
    heading, action = st.columns([4, 1], vertical_alignment="center")
    with heading:
        st.subheader(title, anchor=False)
        st.caption(subtitle)
    action.button(
        "New scan", key="again", icon=":material/add:", width="stretch", on_click=ui.reset_report
    )


def display_image(report):
    holes, raw = report["holes"], report["source"]
    frame = decode(raw)
    h, w = frame.shape[:2]
    results_header(
        "Photo analysis", "Select a severity to isolate its squares, or choose Original to compare."
    )
    view, details = st.columns([2.05, 1], gap="medium")
    with view, st.container(key="view"):
        options = (
            ["All"]
            + [s.capitalize() for s in PALETTE if any(p.severity == s for p in holes)]
            + ["Original"]
        )
        focus = "Original"
        if holes:
            focus = (
                st.segmented_control(
                    "Display detections",
                    options,
                    default="All",
                    key="show_level",
                    width="stretch",
                    label_visibility="collapsed",
                    **ui.required_selection(),
                )
                or "All"
            )
        shown = holes if focus == "All" else [p for p in holes if p.severity == focus.lower()]
        # Keep the original pixel coordinates for calibration, CSV and on-device clients.
        # Render small stills on a denser canvas so their lettering survives browser scaling.
        scale = 3 if max(h, w) < 720 else 2 if max(h, w) < 1200 else 1
        marked = annotate(frame, shown, scale=scale, photo=True) if shown else frame
        image = cv2.imencode(".png", marked)[1].tobytes()
        st.image(image, width="stretch")
        ui.label(
            "Original" if focus == "Original" else f"{len(shown)} of {len(holes)} shown",
            f"Source  ·  {w} × {h}",
        )
    with details, st.container(key="insights"):
        if holes:
            top = max(holes, key=priority)
            ui.summary(holes, focus)
            st.html(f"""<div class="rg-speech"><label>Voice alert</label>
            <p>{announcement(top)}</p></div>""")
            st.audio(wav_bytes(voice_pcm(top)), format="audio/wav")
            if report["mismatch"]:
                st.warning("The resolution differs from the calibration. Distance is off.")
            elif report["sample"]:
                st.caption("Distance is off for the sample. Open Dashcam to hear a 50 m example.")
            elif top.meters is None:
                st.caption(
                    "Distance needs a matching camera calibration and a pothole within its measured range."
                )
            else:
                st.caption("Distance is estimated from the camera calibration.")
        else:
            st.success("Road recognized. No potholes detected.")
        st.download_button(
            "Download photo",
            image,
            "roadguard.png",
            "image/png",
            on_click="ignore",
            icon=":material/download:",
            type="primary",
            width="stretch",
        )
        if holes:
            out, writer = log_header()
            log_frame(writer, 0, 0, holes)
            st.download_button(
                "Download detections",
                out.getvalue(),
                "potholes.csv",
                "text/csv",
                on_click="ignore",
                icon=":material/table_view:",
                width="stretch",
            )
    if holes:
        data = [
            {
                "Size": p.severity.capitalize(),
                **({"Lane": p.lane} if p.lane else {}),
                **({"Estimate (m)": p.meters} if p.meters else {}),
                "Square (source px)": str(p.box),
            }
            for p in holes
        ]
        with st.expander("Pothole details"):
            st.caption(
                "Size reflects how much of the image each detection covers. It cannot measure depth."
            )
            st.dataframe(data, hide_index=True, width="stretch")


def display_video(result):
    results_header("Video analysis", f"{result.frames} frames reviewed")
    with st.container(key="player"):
        st.video(result.video, format="video/mp4")
    if result.with_potholes:
        st.write(
            f"Potholes detected in **{result.with_potholes} of {result.frames}** frames. "
            f"**{result.warnings}** spoken warning{'s' if result.warnings != 1 else ''}."
        )
    else:
        st.success("Road recognized. No potholes detected.")
    a, b = st.columns(2)
    a.download_button(
        "Download video",
        result.video,
        "roadguard.mp4",
        "video/mp4",
        on_click="ignore",
        icon=":material/download:",
        width="stretch",
        type="primary",
    )
    b.download_button(
        "Download detections",
        result.log,
        "potholes.csv",
        "text/csv",
        on_click="ignore",
        icon=":material/table_view:",
        width="stretch",
    )


def review(mode):
    photo = mode == "Photo"
    settings, preview = st.columns([1, 1.88], gap="medium")
    with settings, st.container(key="setup"):
        st.subheader("Road photo" if photo else "Road video", anchor=False)
        upload = st.file_uploader(
            "Choose a road photo" if photo else "Choose a road video",
            type=PHOTOS if photo else MOVIES,
            label_visibility="collapsed",
            key=f"source_{mode}",
            **upload_limit(20 if photo else 200),
        )
        if not photo:
            st.caption("Up to 900 frames at 1080p. A road must be visible in every frame.")
        sample = False
        submitted = False
        if upload is not None:
            submitted = st.button(
                "Analyze photo" if photo else "Analyze video",
                icon=":material/document_scanner:",
                type="primary",
                width="stretch",
            )
        elif photo:
            st.html('<div class="rg-or">or</div>')
            sample = st.button(
                "Try Sample Road Photo", type="primary", icon=":material/play_arrow:", width="stretch"
            )
        if photo:
            zoom = st.toggle("Scan for smaller potholes", True, help="Runs two extra zoomed views.")
        else:
            voice = st.toggle("Add spoken warnings", True)
            st.caption("The export replaces the original audio. Voice alerts need two matching frames.")
        with st.expander("Camera calibration", icon=":material/straighten:"):
            st.caption("Optional. Upload camera.json to hear estimated metres for your own camera.")
            config = st.file_uploader(
                "Camera calibration (optional)",
                type=["json"],
                key="config",
                **upload_limit(1),
                label_visibility="collapsed",
            )
            if config is None:
                st.caption("Create this file under Calibrate.")
    if not (sample or submitted):
        with preview, st.container(key="view"):
            if upload is not None:
                ui.label("Ready to scan", "Photo" if photo else "Video")
                if photo:
                    st.image(decode(upload.getvalue()), channels="BGR", width="stretch")
                else:
                    st.write(
                        "Select **Analyze video** to check this recording and export your results."
                    )
            else:
                ui.label("Sample road", "Photo" if photo else "Waiting for footage")
                st.image(str(SAMPLE), width="stretch")
        return
    calibration = None
    if config and not sample:
        try:
            calibration = Calibration(**json.loads(config.getvalue()))
        except (ValueError, TypeError, UnicodeError) as exc:
            raise ValueError("Invalid calibration file. Use Calibrate to create camera.json.") from exc
    with preview:
        if photo:
            raw = SAMPLE.read_bytes() if sample else upload.getvalue()
            frame = decode(raw)
            mismatch = bool(calibration and frame.shape[:2] != (calibration.height, calibration.width))
            with st.spinner("Checking the road and locating potholes…"):
                result = engine().analyze(frame, calibration, zoom=zoom)
            if not result.road:
                raise NotRoad(NO_ROAD)
            st.session_state.report = {
                "source": raw,
                "holes": result.potholes,
                "sample": sample,
                "mismatch": mismatch,
            }
        else:
            st.session_state.report = analyze_video(upload, calibration, voice)
    st.rerun()


def dashcam_setup():
    left, right = st.columns([1, 1.4], gap="medium")
    with left, st.container(key="local"):
        st.subheader("Local camera setup", anchor=False)
        st.write("Run this command on the computer connected to your camera and display.")
        st.code("python dashcam.py --camera 0 --open", language="bash")
        st.write(
            "Select **Side panel only** for a narrow screen. Choose **Enable voice** while parked."
        )
        st.link_button(
            "Open the dashcam guide",
            ui.REPO + "/blob/main/docs/dashcam.md",
            icon=":material/open_in_new:",
            width="stretch",
        )
        st.caption(
            "The stream stays on your computer. Keep camera URLs and passwords out of the web app."
        )
    with right, st.container(key="view"):
        ui.label("Display preview", "Recorded sample")
        st.image(str(ui.HERE.parent / "docs/dashcam-preview.png"), width="stretch")
        ui.label("Voice preview", "Example · 50 m")
        st.audio(
            wav_bytes(voice_pcm(Pothole((0, 0, 0, 0), "hazardous", meters=50))), format="audio/wav"
        )
        with st.expander("Connect a calibrated camera"):
            st.code("python dashcam.py --camera 0 --calibration camera.json --open", language="bash")


def main():
    mode = ui.shell()
    report = st.session_state.get("report")
    if report is None:
        ui.banner(mode)
        if mode == "Dashcam":
            dashcam_setup()
        elif mode == "Calibrate":
            calibration_setup()
        else:
            review(mode)
    elif mode == "Photo":
        display_image(report)
    elif mode == "Video":
        display_video(report)
    ui.footer()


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
