import io
import json
from typing import Any, List, Literal, Optional, cast

import cv2
import numpy as np
import numpy.typing as npt
import streamlit as st
from PIL import Image
from utils import (
    capture_frame,
    detect_circles,
    draw_circles,
    get_edges,
    list_available_cameras,
    preprocess_for_circles,
)

# Sensible starting values for cv2.HoughCircles. Kept in one place so the
# "Reset parameters" button and the sliders share a single source of truth.
DEFAULT_PARAMS: dict[str, float] = {
    "blur_kernel_size": 5,
    "dp": 1.2,
    "min_dist": 20,
    "param1": 100,
    "param2": 30,
    "min_radius": 0,
    "max_radius": 0,
}


@st.cache_data(show_spinner=False)
def get_available_cameras() -> List[tuple[int, str]]:
    """Cached camera enumeration so it doesn't re-run on every Streamlit rerun."""
    return list_available_cameras()


def circle_controls() -> dict[str, float]:
    """Render the sidebar sliders and return the current parameter values."""
    st.sidebar.subheader("⚙️ Hough Circle Parameters")

    if st.sidebar.button("↩️ Reset parameters"):
        for key, value in DEFAULT_PARAMS.items():
            st.session_state[key] = value

    st.sidebar.markdown("**Pre-processing**")
    blur_kernel_size = st.sidebar.slider(
        "Median blur kernel",
        1,
        31,
        int(DEFAULT_PARAMS["blur_kernel_size"]),
        step=2,
        key="blur_kernel_size",
        help="Smooths the image before detection. Larger = less noise but "
        "softer edges. Must be odd.",
    )

    st.sidebar.markdown("**Accumulator**")
    dp = st.sidebar.slider(
        "dp (inverse resolution)",
        1.0,
        3.0,
        float(DEFAULT_PARAMS["dp"]),
        step=0.1,
        key="dp",
        help="Accumulator resolution vs. image resolution. 1 = same size; "
        "larger values detect coarser circles faster.",
    )
    min_dist = st.sidebar.slider(
        "minDist (between centres)",
        1,
        500,
        int(DEFAULT_PARAMS["min_dist"]),
        key="min_dist",
        help="Minimum distance between the centres of two detected circles. "
        "Too small → many neighbouring false circles.",
    )

    st.sidebar.markdown("**Edge & vote thresholds**")
    param1 = st.sidebar.slider(
        "param1 (Canny upper)",
        1,
        300,
        int(DEFAULT_PARAMS["param1"]),
        key="param1",
        help="Upper threshold of the internal Canny edge detector. "
        "See the 'Edges' panel to tune this visually.",
    )
    param2 = st.sidebar.slider(
        "param2 (accumulator threshold)",
        1,
        200,
        int(DEFAULT_PARAMS["param2"]),
        key="param2",
        help="Vote threshold for centres. Smaller = more circles "
        "(including false ones); larger = only strong circles.",
    )

    st.sidebar.markdown("**Radius range (pixels, 0 = unbounded)**")
    min_radius = st.sidebar.slider(
        "minRadius",
        0,
        500,
        int(DEFAULT_PARAMS["min_radius"]),
        key="min_radius",
    )
    max_radius = st.sidebar.slider(
        "maxRadius",
        0,
        500,
        int(DEFAULT_PARAMS["max_radius"]),
        key="max_radius",
    )

    return {
        "blur_kernel_size": blur_kernel_size,
        "dp": dp,
        "min_dist": min_dist,
        "param1": param1,
        "param2": param2,
        "min_radius": min_radius,
        "max_radius": max_radius,
    }


def load_image() -> Optional[npt.NDArray[np.uint8]]:
    """Return a BGR image from an uploaded file or the selected camera."""
    source: Optional[Literal["Upload Images", "Camera Feed"]] = st.radio(
        "Select input source:",
        ("Upload Images", "Camera Feed"),
        horizontal=True,
    )

    if source == "Upload Images":
        uploaded_files: List[Any] = cast(
            List[Any],
            st.file_uploader(
                "Choose images...",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
            ),
        )
        if not uploaded_files:
            st.info("👆 Upload one or more images to get started.")
            return None
        st.success(f"Uploaded {len(uploaded_files)} image(s).")

        current_image_index = 0
        if len(uploaded_files) > 1:
            current_image_index = int(
                st.number_input(
                    "Select image index",
                    min_value=0,
                    max_value=len(uploaded_files) - 1,
                    value=0,
                    step=1,
                )
            )

        file = uploaded_files[current_image_index]
        # Use getvalue() rather than read(): Streamlit hands back the same
        # UploadedFile on every rerun, so read() would consume the buffer once
        # and return empty bytes on the next slider change.
        pil_image = Image.open(io.BytesIO(file.getvalue()))
        rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
        return cast(npt.NDArray[np.uint8], cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    # source == "Camera Feed"
    if st.button("🔄 Refresh camera list"):
        get_available_cameras.clear()
    available_cameras: List[tuple[int, str]] = get_available_cameras()
    if not available_cameras:
        st.error("No cameras detected.")
        return None
    selected_camera: tuple[int, str] = st.selectbox(
        "Select camera",
        options=available_cameras,
        format_func=lambda camera: camera[1],
    )
    camera_index: int = selected_camera[0]

    # macOS sometimes maps a camera name to the wrong device index, so the
    # built-in camera's light flicks on and an iPhone Continuity Camera opens
    # instead. This escape hatch lets you try indices until the right one opens.
    if st.checkbox("Wrong camera opens? Set the index manually"):
        camera_index = int(
            st.number_input(
                "Camera index",
                min_value=0,
                max_value=10,
                value=int(camera_index),
                step=1,
                key="camera_index_override",
                help="Try 0, 1, 2… until the built-in camera's light stays on "
                "and you get a live image.",
            )
        )

    # Capture into session state so the camera is only opened when you ask for
    # it. Otherwise every slider change would re-open the device and grab a new
    # frame (a ~2s freeze and a flickering camera light on each rerun), which
    # makes tuning impossible.
    if st.button("📸 Capture frame from camera"):
        with st.spinner("Waking up the camera…"):
            frame, error = capture_frame(camera_index)
        if error == "unopened":
            st.session_state.pop("camera_frame", None)
            st.error(
                f"Unable to access camera index {camera_index}. "
                "Try a different index, or 'Refresh camera list' if you "
                "plugged/unplugged a device."
            )
        elif error == "black":
            st.session_state.pop("camera_frame", None)
            st.error(
                "The camera opened but only returned black frames — it may "
                "still be waking up, or it's an iPhone Continuity Camera. Try "
                "again, or pick a different camera index above."
            )
        else:
            st.session_state["camera_frame"] = frame

    frame = st.session_state.get("camera_frame")
    if frame is None:
        st.info(
            "📸 Click **Capture frame from camera** to grab an image to analyse. "
            "The frame stays fixed while you tune the sliders; capture again to "
            "refresh it."
        )
        return None
    return cast(npt.NDArray[np.uint8], frame)


def main() -> None:
    st.set_page_config(page_title="Circle Detection", page_icon="⭕", layout="wide")
    st.title("⭕ Circle Detection Explorer")
    st.caption(
        "Tune the OpenCV Hough Circle Transform live on an uploaded image or "
        "your camera feed."
    )

    image = load_image()
    if image is None:
        return

    params = circle_controls()

    gray, blurred = preprocess_for_circles(image, int(params["blur_kernel_size"]))
    edges = get_edges(blurred, int(params["param1"]))
    circles = detect_circles(
        blurred,
        dp=params["dp"],
        min_dist=int(params["min_dist"]),
        param1=int(params["param1"]),
        param2=int(params["param2"]),
        min_radius=int(params["min_radius"]),
        max_radius=int(params["max_radius"]),
    )
    detected = draw_circles(image, circles)

    count = 0 if circles is None else len(circles)
    st.metric("Circles detected", count)
    if count == 0:
        st.warning(
            "No circles detected with the current settings. Try lowering "
            "**param2** (accumulator threshold), widening the **radius** range, "
            "or reducing **minDist**. Use the *Edges* panel below to check that "
            "the circle outlines you want are actually showing up."
        )

    # Pipeline view: original → blurred → edges → detected.
    top_left, top_right = st.columns(2)
    with top_left:
        st.subheader("Original")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_container_width=True)
    with top_right:
        st.subheader("Grayscale + median blur")
        st.image(blurred, use_container_width=True)

    bottom_left, bottom_right = st.columns(2)
    with bottom_left:
        st.subheader("Edges (internal Canny)")
        st.image(edges, use_container_width=True)
    with bottom_right:
        st.subheader("Detected circles")
        st.image(cv2.cvtColor(detected, cv2.COLOR_BGR2RGB), use_container_width=True)

    # Parameter export.
    json_string = json.dumps(
        {
            "blur_kernel_size": int(params["blur_kernel_size"]),
            "dp": params["dp"],
            "min_dist": int(params["min_dist"]),
            "param1": int(params["param1"]),
            "param2": int(params["param2"]),
            "min_radius": int(params["min_radius"]),
            "max_radius": int(params["max_radius"]),
        },
        indent=2,
    )
    st.sidebar.subheader("Parameters (JSON)")
    st.sidebar.code(json_string, language="json")
    st.sidebar.download_button(
        label="⬇️ Download parameters",
        data=json_string,
        file_name="circle_detection_params.json",
        mime="application/json",
    )


if __name__ == "__main__":
    main()
