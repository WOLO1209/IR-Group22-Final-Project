"""Extract rectangular tan surfaces from a warehouse RGB colour mask."""
import numpy as np
from scipy import ndimage


def supported_span(counts):
    """Return a contiguous run of dense rows or columns, or None for ambiguity."""
    indices = np.flatnonzero(counts >= 0.7 * counts.max())
    if not len(indices) or indices[-1] - indices[0] + 1 != len(indices):
        return None
    return slice(int(indices[0]), int(indices[-1]) + 1)


def box_regions(mask, min_area, min_fill):
    """Yield pixel rectangles and their foreground fill fraction."""
    # Remove speckle without closing gaps between boxes and adjacent rack faces.
    kernel = np.ones((3, 3), dtype=bool)
    padded = np.pad(mask, 2, mode='edge')
    opened = ndimage.binary_opening(padded, structure=kernel)[2:-2, 2:-2]
    labels, _ = ndimage.label(opened, structure=kernel)
    for label, region in enumerate(ndimage.find_objects(labels), start=1):
        rows, cols = region
        pixels = labels[region] == label
        area = pixels.sum()
        if area < min_area:
            continue
        x, y = cols.start, rows.start
        if area < 0.85 * pixels.size:
            # Thin attached posts and rails contribute few pixels on their axis.
            face_rows = supported_span(pixels.sum(axis=1))
            face_cols = supported_span(pixels.sum(axis=0))
            if face_rows is None or face_cols is None:
                continue
            pixels = pixels[face_rows, face_cols]
            if pixels.sum() < max(min_area, 0.55 * area):
                continue
            x += face_cols.start
            y += face_rows.start
        height, width = pixels.shape
        fill = float(pixels.mean())
        if 0.25 <= width / height <= 4.0 and fill >= min_fill:
            yield x, y, width, height, fill
