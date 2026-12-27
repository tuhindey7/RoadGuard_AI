"""Small, static visual elements for Streamlit. No remote fonts or scripts."""

from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

from .annotations import PALETTE

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/tuhindey7/RoadGuard_AI"
MODES = {"Photo": "image", "Video": "videocam", "Dashcam": "directions_car"}

LOGO = """<svg width="37" height="37" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<path d="M20 2 36 8v10q0 13-16 20Q4 31 4 18V8Z" fill="#56EDC3"/>
<path d="M16 9h8l7 17-11 7-11-7Z" fill="#0B2632"/>
<path d="M20 11v4m0 3v5m0 3v6" stroke="#72F8D1" stroke-width="2.1"/>
</svg>"""

# Winding road on a contour map. Decorative header only, never drawn onto camera images.
ROAD = (
    """<svg class="rg-road" aria-hidden="true" viewBox="0 0 560 166" preserveAspectRatio="xMaxYMid slice">
<defs><linearGradient id="rg-asphalt" x1="0" y1="1" x2="1" y2="0">
<stop stop-color="#167567"/><stop offset="1" stop-color="#3972a1"/></linearGradient></defs>
<g fill="none" stroke-width="1" stroke="#6faea9" opacity=".23">"""
    + "".join(
        f'<path transform="translate({i * 5} {i * 10})" d="M-50 70C55 41 81 -67 165 -19S321 124 417 79S551 -33 680 49"/>'
        for i in range(-16, 18)
    )
    + """</g><g fill="none">
<path d="M49 193C131 59 318 196 364 70S480 34 581 -42" stroke="url(#rg-asphalt)" stroke-width="55"/>
<path d="M49 193C131 59 318 196 364 70S480 34 581 -42" stroke="#101f2e" stroke-width="52"/>
<path d="M49 193C131 59 318 196 364 70S480 34 581 -42" stroke="#71909f" stroke-width="1.7" stroke-dasharray="10 10"/>
<path d="M59 202C140 76 333 201 377 72" stroke="#5df4c3" stroke-width="3" stroke-linecap="round"/>
<circle cx="377" cy="72" r="21" stroke="#5df4c3" fill="#5df4c3" fill-opacity=".12" stroke-opacity=".34"/>
<circle cx="377" cy="72" r="8" stroke="#dcfff5" fill="#5df4c3" stroke-width="3"/>
</g></svg>"""
)


def svg_data(svg):
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return b64encode(svg.encode()).decode()


# A versioned component name also refreshes the viewer for an already open report.
photo_viewer = st.components.v2.component(
    "roadguard_photo_v3_export",
    html=(HERE / "photo_viewer.html").read_text(encoding="utf-8"),
    css=(HERE / "photo_viewer.css").read_text(encoding="utf-8"),
    js=(HERE / "photo_viewer.js").read_text(encoding="utf-8"),
)


def reset_report():
    st.session_state.pop("report", None)
    st.session_state.pop("report_model", None)


@lru_cache(maxsize=1)
def theme():
    css = (HERE / "theme.css").read_text(encoding="utf-8")
    webfont = b64encode((HERE.parent / "assets/fonts/inter-bold.woff").read_bytes()).decode()
    css = (
        css.replace("FONT_BYTES", webfont)
        .replace("ROAD_BYTES", svg_data(ROAD))
        .replace("LOGO_BYTES", svg_data(LOGO))
    )
    return "<style>" + css + "</style>"


def shell():
    st.html(theme())
    with st.container(key="mast"):
        brand, links = st.columns([1, 1.75], vertical_alignment="center")
        brand.html('<div class="rg-logo"><span>RoadGuard <b>AI</b></span></div>')
        return (
            links.segmented_control(
                "Source",
                list(MODES),
                default="Photo",
                key="mode",
                label_visibility="collapsed",
                format_func=lambda mode: f":material/{MODES[mode]}: {mode}",
                on_change=reset_report,
                **required_selection(),
            )
            or "Photo"
        )


def required_selection():
    # Older Community Cloud versions permit deselection, so also keep a default view.
    from inspect import signature

    return {"required": True} if "required" in signature(st.segmented_control).parameters else {}


def banner(mode):
    titles = {
        "Photo": (
            "See what the road",
            "hides.",
            "Find potholes in a road photo and hear the warning.",
        ),
        "Video": (
            "Review the road",
            "in motion.",
            "Mark potholes in your footage and export a video with voice alerts.",
        ),
        "Dashcam": (
            "Connect your",
            "dashcam.",
            "Run the camera on your computer. Start with the sample before connecting a live feed.",
        ),
    }
    title, accent, hint = titles[mode]
    st.html(f"""<div class="rg-banner"><div class="rg-road" aria-hidden="true"></div><div class="rg-title">
        <h1>{title} <span>{accent}</span></h1><p>{hint}</p></div></div>""")


def label(text, extra=""):
    st.html(f'<div class="rg-label">{escape(text)}<span>{escape(extra)}</span></div>')


def summary(holes):
    heading = "Pothole detected" if len(holes) == 1 else "Potholes detected"
    stats = "".join(
        f'<div style="--accent:{color}"><b>{sum(p.severity == level for p in holes)}</b>'
        f"<span>{level.capitalize()}</span></div>"
        for level, color in PALETTE.items()
    )
    st.html(f"""<div class="rg-result"><span>{len(holes)}</span>
        <h2>{heading}</h2></div><div class="rg-stats">{stats}</div>""")


def details(holes):
    lane = any(p.lane for p in holes)
    cells = "".join(
        f"<tr><td>{i}</td><td>{escape(p.severity.capitalize())}</td>"
        + (f"<td>{escape(p.lane or '—')}</td>" if lane else "")
        + f"<td>{escape(str(p.box))}</td></tr>"
        for i, p in enumerate(holes, 1)
    )
    label = "<th>Lane</th>" if lane else ""
    st.html(f"""<div class="rg-table"><table><thead><tr><th>#</th><th>Size</th>{label}
        <th>Square (source px)</th></tr></thead><tbody>{cells}</tbody></table></div>""")


def step(number, title, hint):
    st.html(f"""<div class="rg-step"><span>{number}</span>
        <div><b>{escape(title)}</b><p>{escape(hint)}</p></div></div>""")


def footer(model_label):
    st.html(f"""<div class="rg-footer">
        <span><b>{escape(model_label)}</b> &nbsp; Research preview. Review while parked. Detections can be wrong.
        Never rely on them for driving decisions.</span>
        <a href="{REPO}" target="_blank" rel="noopener noreferrer">View on GitHub ↗</a>
        </div>""")
