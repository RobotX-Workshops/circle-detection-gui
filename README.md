# ⭕ Circle Detection Explorer

A GUI for exploring **circle detection** (the OpenCV Hough Circle Transform) on
uploaded images or a live camera feed. Adjust every parameter with sliders and
watch the whole pipeline — grayscale → blur → edges → detected circles — update
in real time.

This is a sibling of the [HSV Picker GUI](../hsv-color-picker-gui): same layout,
same workflow, but for finding circles instead of filtering colours.

## 📦 Prerequisites

- Python 3.12.3 or higher

## 🚀 Getting Started

Before diving into the algorithms, make sure you have the required tools and libraries installed.

1. [Setup your development environment](./docs/setting_up_the_environment.md).
2. Run the command to start the GUI:

Use the run script to start the GUI:
```bash
./run
```

Or run the following command directly:

```bash
streamlit run ./gui/main.py --server.port 8503
```

3. Open the link in your browser: [http://localhost:8503/](http://localhost:8503/)

## 🎛️ Understanding the Parameters

Circle detection uses `cv2.HoughCircles`. Each slider maps directly to one of its arguments:

| Parameter | What it does |
|-----------|--------------|
| **Median blur kernel** | Smooths the image before detection. Larger removes more noise but softens edges. Must be odd. |
| **dp** | Inverse ratio of accumulator resolution to image resolution. `1` = same resolution; larger finds coarser circles faster. |
| **minDist** | Minimum distance between the centres of two detected circles. Too small produces many overlapping false circles. |
| **param1** | Upper threshold for the internal Canny edge detector (the lower one is half of it). Use the **Edges** panel to tune it visually. |
| **param2** | Accumulator vote threshold for circle centres. Smaller = more circles (including false ones); larger = only strong circles. |
| **minRadius / maxRadius** | Restrict the size of circles to detect, in pixels. `0` means unbounded. |

### How to tune it

1. Start with the **Edges** panel and adjust **param1** until the circle outlines
   you care about are clean and continuous.
2. Lower **param2** until your circles appear, then raise it just enough to drop
   the false positives.
3. Set **minRadius / maxRadius** to ignore blobs that are the wrong size, and
   raise **minDist** if you get clusters of overlapping detections.

Detected circles are drawn in green with a red centre dot, and the current
parameters can be exported as JSON from the sidebar.
