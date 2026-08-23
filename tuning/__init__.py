"""Headless parameter tuning for the Hough circle detector.

The GUI in :mod:`gui.main` lets you tune ``cv2.HoughCircles`` by hand on one
image. This package does the same job automatically across a folder of images
whose true circle counts are known, and records the parameters that reproduce
those counts.

Entry point: ``python -m tuning --help``.
"""
