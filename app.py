"""Hosted file review. Camera streams and credentials stay in the local bridge."""

import logging
from functools import partial
from inspect import signature
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import streamlit as st

from src import ui
from src.alerts import announcement, priority, voice_pcm, wav_bytes
from src.models import selected_model
from src.photo import marked_png, photo_data, read_photo
from src.pipeline import SAMPLE, Pothole, RoadGuard
from src.road_scene import NO_ROAD
from src.video_processor import NotRoad, log_frame, log_header, process_video

st.set_page_config(page_title="RoadGuard AI | Pothole detection", page_icon="🛣️", layout="wide")
PHOTOS = ["jpg", "jpeg", "png", "webp"]
MOVIES = ["mp4", "mov", "avi", "mkv", "webm"]


# Streamlit can keep resources alive while imported classes change on deploy.
# Pass the implementation revision as an ordinary (hashed) argument to both
# caches. Never reuse an engine or sample from a different pipeline version.
MODEL = selected_model()
REVISION = tuple(
    (path.name, path.stat().st_mtime_ns, path.stat().st_size)
    for path in (
        ui.HERE / "models.py",
        ui.HERE / "pipeline.py",
        ui.HERE / "detector.py",
        ui.HERE / "pavement.py",
        ui.HERE / "road_scene.py",
        ui.HERE / "runtime.py",
        ui.HERE / "roi_severity.py",
        ui.HERE / "annotations.py",
        ui.HERE / "photo.py",
        MODEL.path,
        MODEL.pavement,
    )
    if path is not None
)


def upload_limit(mb):
    return (
        {"max_upload_size": mb}
        if "max_upload_size" in signature(st.file_uploader).parameters
        else {}
    )


@st.cache_resource(max_entries=1, show_spinner="Preparing the vision models…")
def engine(revision):
    return RoadGuard()


def scan_photo(raw, zoom, revision):
    frame, mime = read_photo(raw)
    result = engine(revision).analyze(frame, zoom=zoom, render=False, photo=True)
    if not result.road:
        raise NotRoad(NO_ROAD)
    h, w = frame.shape[:2]
    return {"holes": result.potholes, "viewer": photo_data(raw, mime, w, h, result.potholes)}


@st.cache_data(max_entries=2, show_spinner=False)
def scan_sample(zoom, revision):
    # Only the bundled demo is shared. User photos stay in their own session.
    return scan_photo(SAMPLE.read_bytes(), zoom, revision)


def analyze_video(upload, voice):
    bar = st.progress(0, text="Checking the road…")

    last_update = 0.0

    def update(done, total):
        nonlocal last_update
        now = monotonic()
        if done != total and now - last_update < 0.2:
            return
        last_update = now
        bar.progress(
            min(1.0, done / max(total, 1)), text=f"Checking frame {done} of {total or '?'}"
        )

    try:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "upload.video"
            path.write_bytes(upload.getbuffer())
            result = process_video(
                path, engine(REVISION), voice=voice, progress=update, max_frames=900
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
    holes = report["holes"]
    # An already-open tab may contain the previous release's raw photo report.
    # Preserve its detections and prepare the new viewer exactly once.
    if "viewer" not in report:
        raw = report["source"]
        frame, mime = read_photo(raw)
        height, width = frame.shape[:2]
        report = {"holes": holes, "viewer": photo_data(raw, mime, width, height, holes)}
        st.session_state.report = report
    results_header(
        "Photo analysis",
        "Filter the photo by severity or choose Original to compare. Totals cover the whole photo.",
    )
    view, details = st.columns([2.05, 1], gap="medium")
    with view, st.container(key="view"):
        ui.photo_viewer(data=report["viewer"], key="road_photo")
    with details, st.container(key="insights"):
        if holes:
            top = max(holes, key=priority)
            ui.summary(holes)
            st.html(f"""<div class="rg-speech"><label>Voice alert</label>
            <p>{announcement(top)}</p></div>""")
            st.audio(wav_bytes(voice_pcm(top)), format="audio/wav")
        else:
            st.success("Road recognized. No potholes detected.")
        with st.popover("Download photo", icon=":material/image:", width="stretch"):
            st.caption("Choose a PNG to save. The preview stays on your current filter.")
            # Older local installs expect bytes. Current Streamlit renders only on click.
            deferred = tuple(map(int, st.__version__.split(".")[:2])) >= (1, 68)
            for view_name in report["viewer"]["views"]:
                render = partial(marked_png, report["viewer"], holes, view_name)
                st.download_button(
                    "All detections" if view_name == "All" else view_name,
                    render if deferred else render(),
                    f"roadguard-{view_name.lower()}.png",
                    "image/png",
                    on_click="ignore",
                    width="stretch",
                )
        if holes:
            out, writer = log_header()
            log_frame(writer, 0, 0, holes)
            st.download_button(
                "Download all detections",
                out.getvalue(),
                "potholes.csv",
                "text/csv",
                on_click="ignore",
                icon=":material/table_view:",
                width="stretch",
            )
    if holes:
        with st.expander("Pothole details"):
            st.caption(
                "Size reflects how much of the image each detection covers. It cannot measure depth."
            )
            ui.details(holes)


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
                "Try Sample Road Photo",
                type="primary",
                icon=":material/play_arrow:",
                width="stretch",
            )
        if photo:
            zoom = st.toggle(
                "Check two zoomed views",
                MODEL.photo_zoom,
                help="Also scan two crops. This takes longer and can add false detections.",
            )
        else:
            voice = st.toggle("Add spoken warnings", True)
            st.caption(
                "The export replaces the original audio. Voice alerts need two matching frames."
            )
    if not (sample or submitted):
        with preview, st.container(key="view"):
            if upload is not None:
                ui.label("Ready to scan", "Photo" if photo else "Video")
                if photo:
                    st.image(read_photo(upload.getvalue())[0], channels="BGR", width="stretch")
                else:
                    st.write(
                        "Select **Analyze video** to check this recording and export your results."
                    )
            else:
                ui.label("Sample road", "Photo" if photo else "Waiting for footage")
                st.image(str(SAMPLE), width="stretch")
        return
    with preview:
        if photo:
            with st.spinner("Checking the road and locating potholes…"):
                st.session_state.report = (
                    scan_sample(zoom, REVISION)
                    if sample
                    else scan_photo(upload.getvalue(), zoom, REVISION)
                )
        else:
            st.session_state.report = analyze_video(upload, voice)
    st.session_state.report_model = MODEL.label
    st.rerun()


def dashcam_setup():
    left, right = st.columns([1, 1.4], gap="medium")
    with left, st.container(key="local"):
        st.subheader("Start on Windows", anchor=False)
        ui.step(
            1,
            "Get the app",
            "Install Python 3.12 on your computer. Download the ZIP and choose Extract All.",
        )
        st.link_button(
            "Download project ZIP",
            ui.REPO + "/archive/refs/heads/main.zip",
            icon=":material/download:",
            width="stretch",
            type="primary",
        )
        ui.step(
            2,
            "Check the display",
            "Open Start-RoadGuard.bat in the extracted folder. Allow time for the first install. Choose 5 for a sample road, then Test sound.",
        )
        ui.step(
            3,
            "Connect your camera",
            "Stop the test with Ctrl+C. Open the launcher again and pick the option that matches your camera.",
        )
        with st.expander("USB camera · 2 or 3"):
            st.write(
                "Connect the USB cable. Select webcam or PC camera mode on the dashcam. Close other camera apps. Try **2** first. If the laptop camera opens, stop and try **3**."
            )
        with st.expander("Wi-Fi camera · 4"):
            st.write(
                "Connect the computer to the camera’s network. Choose **4** and paste the direct RTSP or HTTP video address from your camera manual into the local window. The address stays hidden as you type."
            )
        with st.expander("Saved recording · 6"):
            st.write(
                "If your camera only saves files, copy a road video to your computer. Choose **6**, then drag the file into the window and press Enter."
            )
        ui.step(
            4,
            "Set up the screen",
            "Look for Camera connected. Move the browser to a connected second monitor and choose Side panel only if needed. Select Enable voice while parked.",
        )
        st.link_button(
            "Full guide and troubleshooting",
            ui.REPO + "/blob/main/docs/dashcam.md",
            icon=":material/open_in_new:",
            width="stretch",
        )
    with right, st.container(key="view"):
        ui.label("Display preview", "Sample road")
        st.image(str(ui.HERE.parent / "docs/dashcam-preview.png"), width="stretch")
        ui.label("Voice preview", "Example · 50 m")
        st.audio(
            wav_bytes(voice_pcm(Pothole((0, 0, 0, 0), "hazardous", meters=50))), format="audio/wav"
        )
        st.caption(
            "The voice clip is an example. The web app cannot connect to a car screen. Use a computer with a compatible camera and display input."
        )
        with st.expander("macOS, Linux or command line"):
            st.write(
                "Open a terminal in the extracted folder with Python 3.12. Run each line in order."
            )
            st.code(
                "python3 -m venv .venv\nsource .venv/bin/activate\npython -m pip install -r requirements.txt\npython dashcam.py --demo --open",
                language="bash",
            )
            st.write(
                "Press Ctrl+C after the demo. Connect your camera and run the USB command below. For Wi-Fi, replace `--camera 0` with `--stream`."
            )
            st.code("python dashcam.py --camera 0 --open", language="bash")


def main():
    mode = ui.shell()
    report = st.session_state.get("report")
    if report is None:
        ui.banner(mode)
        if mode == "Dashcam":
            dashcam_setup()
        else:
            review(mode)
    elif mode == "Photo":
        display_image(report)
    elif mode == "Video":
        display_video(report)
    # A report already open during an upgrade still belongs to its original model.
    ui.footer(
        MODEL.label if report is None else st.session_state.get("report_model", "Earlier scan")
    )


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
