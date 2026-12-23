"""Bird's-eye-view (BEV) rasterisation of LiDAR and radar returns.

Both projections are pure NumPy so they can be unit tested without ROS.
The default parameters reproduce the projections used to generate the
original training images (600 x 600 px, white points on black).
"""

import numpy as np

BEV_SIZE = 600


def lidar_to_bev(points, extent=10.0, pixels_per_metre=30.0, size=BEV_SIZE):
    """Rasterise LiDAR points within +/-``extent`` metres of the sensor.

    Args:
        points: (N, >=2) array of x (forward), y (left) coordinates in metres.
            Extra columns (z, intensity, ...) are ignored.
        extent: half-width of the square region of interest, in metres.
        pixels_per_metre: resolution of the output image.
        size: output image height and width in pixels.

    Returns:
        (size, size, 3) uint8 image. Row index grows with x, column with y.
    """
    image = np.zeros((size, size, 3), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return image
    pts = pts.reshape(len(pts), -1)
    x, y = pts[:, 0], pts[:, 1]
    keep = np.isfinite(x) & np.isfinite(y)
    keep &= (np.abs(x) < extent) & (np.abs(y) < extent)
    rows = (pixels_per_metre * (x[keep] + extent)).astype(np.int64)
    cols = (pixels_per_metre * (y[keep] + extent)).astype(np.int64)
    inside = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
    image[rows[inside], cols[inside]] = 255
    return image


# Each radar return is drawn once exactly and then again with Gaussian jitter
# of these standard deviations (metres) to densify the sparse radar image.
RADAR_JITTER_STD = (0.0, 0.3, 0.3, 0.3, 0.5, 0.7)


def radar_to_bev(points, pixels_per_metre=2.5, lateral_offset=120.0,
                 forward_offset=2.0, jitter_std=RADAR_JITTER_STD,
                 size=BEV_SIZE, rng=None):
    """Rasterise radar detections into a BEV image.

    Args:
        points: (N, >=2) array of x (forward), y (left) coordinates in metres.
        pixels_per_metre: resolution of the output image.
        lateral_offset: y offset in metres added before projection.
        forward_offset: x offset in metres added before projection.
        jitter_std: one copy of every point is drawn per entry, displaced by
            Gaussian noise with that standard deviation (0 means exact).
        size: output image height and width in pixels.
        rng: optional ``numpy.random.Generator`` for reproducible jitter.

    Returns:
        (size, size, 3) uint8 image. Columns grow with x, rows shrink with y.
    """
    image = np.zeros((size, size, 3), dtype=np.uint8)
    pts = np.asarray(points, dtype=np.float64)
    if pts.size == 0:
        return image
    pts = pts.reshape(len(pts), -1)
    x, y = pts[:, 0], pts[:, 1]
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    rng = np.random.default_rng() if rng is None else rng
    for std in jitter_std:
        if std > 0:
            jx = x + rng.normal(0.0, std, size=x.shape)
            jy = y + rng.normal(0.0, std, size=y.shape)
        else:
            jx, jy = x, y
        rows = size - (pixels_per_metre * (jy + lateral_offset)).astype(np.int64)
        cols = (pixels_per_metre * (jx + forward_offset)).astype(np.int64)
        inside = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
        image[rows[inside], cols[inside]] = 255
    return image
