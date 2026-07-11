import json
import platform
import subprocess
import time
from typing import Literal, Optional, cast

import cv2
import numpy as np
import numpy.typing as npt


def _macos_camera_names() -> list[str]:
    """Camera names as macOS reports them, in AVFoundation device order."""
    try:
        output = subprocess.run(
            ["system_profiler", "SPCameraDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        cameras = json.loads(output).get("SPCameraDataType", [])
        return [cam.get("_name", f"Camera {i}") for i, cam in enumerate(cameras)]
    except Exception:
        return []


def list_available_cameras(max_index: int = 5) -> list[tuple[int, str]]:
    """Return (device_index, label) for each available camera.

    On macOS the device list comes from ``system_profiler`` so cameras get real
    names (e.g. "FaceTime HD Camera" vs an iPhone Continuity Camera) and we avoid
    probing out-of-range indices. Elsewhere we fall back to probing indices.
    """
    if platform.system() == "Darwin":
        names = _macos_camera_names()
        if names:
            return list(enumerate(names))

    cameras: list[tuple[int, str]] = []
    for i in range(max_index):
        cap = _open_capture(i)
        if cap.isOpened():
            cameras.append((i, f"Camera {i}"))
        cap.release()
    return cameras


def _open_capture(index: int) -> cv2.VideoCapture:
    """Open a capture device, preferring the AVFoundation backend on macOS.

    Letting OpenCV pick its default backend on macOS can select the wrong
    device (e.g. an iPhone Continuity Camera instead of the built-in one).
    Requesting AVFoundation explicitly makes the ``index`` map to the same
    device order the OS uses.
    """
    if platform.system() == "Darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def capture_frame(
    index: int,
    warmup_frames: int = 40,
    warmup_delay: float = 0.05,
) -> tuple[Optional[npt.NDArray[np.uint8]], Optional[Literal["unopened", "black"]]]:
    """Capture a single non-black frame from the camera at ``index``.

    Cameras return black frames for a moment after opening while the sensor
    warms up, so we poll for up to ``warmup_frames`` reads (with a short delay
    between each) and only accept a frame that actually contains signal. This
    avoids the "green light flicks on then a black image appears" behaviour.

    Returns ``(frame, None)`` on success, or ``(None, reason)`` where ``reason``
    is ``"unopened"`` (device wouldn't open) or ``"black"`` (opened but never
    produced a real frame).
    """
    cap = _open_capture(index)
    try:
        if not cap.isOpened():
            return None, "unopened"
        for _ in range(warmup_frames):
            ret, frame = cap.read()
            if (
                ret
                and frame is not None
                and cv2.countNonZero(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            ):
                return cast(npt.NDArray[np.uint8], frame), None
            time.sleep(warmup_delay)
        return None, "black"
    finally:
        cap.release()


def preprocess_for_circles(
    image: npt.NDArray[np.uint8],
    blur_kernel_size: int = 5,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8]]:
    """Convert to grayscale and apply a median blur.

    ``HoughCircles`` works on a single-channel image and is very sensitive to
    noise, so a blur is strongly recommended. A median blur is used here (rather
    than Gaussian) because it preserves circular edges well while removing the
    speckle that produces spurious detections.

    Returns ``(gray, blurred)`` so the app can show both stages of the pipeline.
    """
    gray = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    # Kernel size for medianBlur must be odd and >= 1.
    ksize = max(1, blur_kernel_size)
    if ksize % 2 == 0:
        ksize += 1
    blurred = cast(npt.NDArray[np.uint8], cv2.medianBlur(gray, ksize))
    return gray, blurred


def get_edges(
    blurred: npt.NDArray[np.uint8],
    param1: int,
) -> npt.NDArray[np.uint8]:
    """Canny edges for visualisation only.

    ``HoughCircles`` runs Canny internally using ``param1`` as the upper
    threshold (and half of it as the lower threshold). Recreating those edges
    here lets you *see* what the accumulator is actually working from, which
    makes tuning ``param1`` far more intuitive.
    """
    return cast(npt.NDArray[np.uint8], cv2.Canny(blurred, param1 // 2, param1))


def detect_circles(
    blurred: npt.NDArray[np.uint8],
    dp: float = 1.2,
    min_dist: int = 20,
    param1: int = 100,
    param2: int = 30,
    min_radius: int = 0,
    max_radius: int = 0,
) -> npt.NDArray[np.int32] | None:
    """Run the Hough Circle Transform.

    Parameters mirror ``cv2.HoughCircles``:
        dp:         Inverse ratio of accumulator resolution to image resolution.
        min_dist:   Minimum distance between the centres of detected circles.
        param1:     Upper threshold for the internal Canny edge detector.
        param2:     Accumulator threshold for the centres — smaller means more
                    (including false) circles are detected.
        min_radius: Minimum circle radius in pixels (0 = no minimum).
        max_radius: Maximum circle radius in pixels (0 = no maximum).

    Returns an ``(N, 3)`` int array of ``(x, y, radius)`` rows, or ``None`` when
    nothing is found.
    """
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=dp,
        minDist=min_dist,
        param1=param1,
        param2=param2,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return None
    return np.round(circles[0, :]).astype(np.int32)


def draw_circles(
    image: npt.NDArray[np.uint8],
    circles: npt.NDArray[np.int32] | None,
    circle_color: tuple[int, int, int] = (0, 255, 0),
    centre_color: tuple[int, int, int] = (0, 0, 255),
) -> npt.NDArray[np.uint8]:
    """Draw detected circles and their centres onto a copy of ``image``."""
    output = image.copy()
    if circles is None:
        return output
    for x, y, r in circles:
        cv2.circle(output, (int(x), int(y)), int(r), circle_color, 2)
        cv2.circle(output, (int(x), int(y)), 2, centre_color, 3)
    return output
