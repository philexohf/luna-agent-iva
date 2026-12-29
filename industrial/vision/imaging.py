"""Read-only image quality cues. Never used for the detector verdict or release gate."""

from math import ceil


def _highlight(mask, original):
    """Largest four-connected bright patch, projected back to original pixels."""
    h, w = mask.shape
    count = int(mask.sum())
    minimum = max(8, ceil(mask.size * .001))
    if not minimum <= count <= mask.size * .15:
        return None
    best = None
    for y, x in zip(*mask.nonzero()):
        if not mask[y, x]:
            continue
        left = right = int(x)
        top = bottom = int(y)
        stack = [(left, top)]
        mask[y, x] = False
        area = 0
        while stack:
            a, b = stack.pop()
            area += 1
            left, right = min(left, a), max(right, a)
            bottom = max(bottom, b)
            for u, v in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                if 0 <= u < w and 0 <= v < h and mask[v, u]:
                    mask[v, u] = False
                    stack.append((u, v))
        if area >= minimum and (best is None or area > best[0]):
            best = area, left, top, right + 1, bottom + 1
    if best is None:
        return None
    area, left, top, right, bottom = best
    width, height = original
    x, y = left * width // w, top * height // h
    return dict(bbox=[x, y, ceil(right * width / w) - x, ceil(bottom * height / h) - y],
                fraction=round(area / mask.size, 6))


def image_quality(gray):
    """Full-frame exposure and bounded-scale focus/highlight diagnostics on PIL L images."""
    import numpy as np

    hist = gray.histogram()
    total = sum(hist)
    dark, bright = sum(hist[:41]) / total, sum(hist[215:]) / total
    hints, signals = [], []
    if bright >= .6:
        signals.append("bright")
        hints.append("画面整体偏亮，核对曝光和背景")
    if dark >= .6:
        signals.append("dark")
        hints.append("画面整体偏暗，核对曝光和光源")

    width, height = gray.size
    scale = min(1, 512 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    pixels = np.asarray(gray.resize(size) if scale < 1 else gray, dtype=np.float32)
    patch = _highlight(pixels >= max(215, float(np.median(pixels)) + 60), gray.size)
    if patch:
        signals.append("highlight")
        hints.append("局部高亮，核对反光、亮色结构或真实缺陷")

    # Compare second and first differences to reduce sensitivity to contrast.
    # A flat field cannot distinguish defocus from a featureless surface.
    focus = None
    if min(size) >= 16 and pixels.std() >= 3:
        center = pixels[1:-1, 1:-1]
        neighbors = (pixels[1:-1, 2:], pixels[2:, 1:-1], pixels[1:-1, :-2], pixels[:-2, 1:-1])
        energy = sum(float(((side - center)**2).mean()) for side in neighbors) / 2
        if energy >= .25:
            lap = sum(neighbors) - 4 * center
            focus = round(float((lap**2).mean()) / energy, 4)
    if focus is not None and focus < .25:
        signals.append("soft")
        hints.append("边缘过渡平缓，核对失焦、运动模糊或表面纹理")
    return dict(dark_fraction=round(dark, 6), bright_fraction=round(bright, 6),
                focus=focus, analysis_size=list(size), highlight=patch, hints=hints, signals=signals)
