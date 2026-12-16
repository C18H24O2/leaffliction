import numpy as np
import cv2
from plantcv import plantcv as pcv
from cv2.typing import MatLike
from dataclasses import dataclass
import matplotlib.pyplot as plt


MIN_COVERAGE = 5.0
BORDER_WIDTH = 6
MIN_BACKGROUND_SAMPLES = 50
MIN_REGION_FRACTION = 0.1
BLUR_KSIZE = (5, 5)
BLUR_THRESHOLD = 128
BLUE = (255, 0, 0)
GREEN = (0, 255, 0)
MAGENTA = (255, 0, 255)
ORANGE = (0, 165, 255)
ROI_THICKNESS = 2
CONTOUR_THICKNESS = 2
LANDMARK_COUNT = 20
LANDMARK_RADIUS = 3
GREEN_HUE_MIN = 35
RED_HUE_MIN = 150
LESION_MIN_SATURATION = 50
LESION_MIN_VALUE = 40
LESION_MIN_AREA = 20
RED = (0, 0, 255)
HISTOGRAM_CHANNELS = (
    ("blue", "blue", "blue"),
    ("blue-yellow", "blue_yellow", "yellow"),
    ("green", "green", "green"),
    ("green-magenta", "green_magenta", "magenta"),
    ("hue", "hue", "blueviolet"),
    ("lightness", "lightness", "dimgray"),
    ("red", "red", "red"),
    ("saturation", "saturation", "cyan"),
    ("value", "value", "orange"),
)


@dataclass
class Context:
    image: MatLike
    blurred: MatLike
    mask: MatLike


def _otsu(distance: np.ndarray) -> MatLike:
    scaled = cv2.normalize(distance, None, 0, 255, cv2.NORM_MINMAX)
    _, mask = cv2.threshold(
        scaled.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return mask


def _border(shape: tuple[int, ...]) -> np.ndarray:
    border = np.zeros(shape[:2], bool)
    border[:BORDER_WIDTH] = border[-BORDER_WIDTH:] = True
    border[:, :BORDER_WIDTH] = border[:, -BORDER_WIDTH:] = True
    return border


def _background_plane(chroma: np.ndarray, samples: np.ndarray) -> np.ndarray:
    height, width = chroma.shape[:2]
    rows, cols = np.mgrid[0:height, 0:width]
    design = np.stack(
        [np.ones_like(cols), cols / width, rows / height], axis=-1
    )
    coef = np.linalg.lstsq(design[samples], chroma[samples], rcond=None)[0]
    return design @ coef


def _keep_main_regions(mask: MatLike) -> MatLike:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, bool)
    keep[1:] = areas >= MIN_REGION_FRACTION * areas.max()
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def _binary_mask(image: MatLike) -> MatLike:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = lab[:, :, 1:]
    border = _border(chroma.shape)
    first_guess = np.median(chroma[border], axis=0)
    rough = _otsu(np.linalg.norm(chroma - first_guess, axis=-1))
    samples = border & (rough == 0)
    if samples.sum() < MIN_BACKGROUND_SAMPLES:
        samples = border
    background = _background_plane(chroma, samples)
    mask = _otsu(np.linalg.norm(chroma - background, axis=-1))
    return pcv.fill_holes(_keep_main_regions(mask))


def build_context(image: MatLike) -> Context:
    binary = _binary_mask(image)
    blurred = pcv.gaussian_blur(binary, ksize=BLUR_KSIZE)
    _, mask = cv2.threshold(blurred, BLUR_THRESHOLD, 255, cv2.THRESH_BINARY)
    return Context(
        image=image, blurred=blurred, mask=_keep_main_regions(mask)
    )


def _mask_bbox(mask: MatLike) -> tuple[int, int, int, int]:
    points = cv2.findNonZero(mask)
    if points is None:
        return 0, 0, mask.shape[1], mask.shape[0]
    return cv2.boundingRect(points)


def transform_original(ctx: Context) -> MatLike:
    return ctx.image


def transform_blur(ctx: Context) -> MatLike:
    return ctx.blurred


def transform_mask(ctx: Context) -> MatLike:
    return pcv.apply_mask(ctx.image, ctx.mask, mask_color="white")


def lesion_mask(ctx: Context) -> MatLike:
    hsv = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)

    leaf = cv2.erode(ctx.mask, np.ones((5, 5), np.uint8), iterations=2)

    # Hue is noise on grey or very dark pixels (glare, shadows): ignore them.
    hue_reliable = (saturation >= LESION_MIN_SATURATION) & (
        value >= LESION_MIN_VALUE
    )
    not_green = (hue < GREEN_HUE_MIN) | (hue > RED_HUE_MIN)
    lesions = (not_green & hue_reliable & (leaf > 0)).astype(np.uint8) * 255

    lesions = cv2.morphologyEx(lesions, cv2.MORPH_OPEN, np.ones((3, 3),
                                                                np.uint8))
    lesions = cv2.morphologyEx(lesions, cv2.MORPH_CLOSE, np.ones((5, 5),
                                                                 np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(lesions, 8)
    cleaned = np.zeros_like(lesions)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= LESION_MIN_AREA:
            cleaned[labels == i] = 255
    return cleaned


def transform_roi(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    lesions = lesion_mask(ctx)

    healthy = cv2.bitwise_and(ctx.mask, cv2.bitwise_not(lesions))
    output[healthy > 0] = GREEN
    output[lesions > 0] = RED

    left, top, width, height = _mask_bbox(ctx.mask)
    cv2.rectangle(
        output,
        (left, top),
        (left + width - 1, top + height - 1),
        BLUE,
        ROI_THICKNESS,
    )
    return output


def transform_analyze(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    contours, _ = cv2.findContours(
        ctx.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return output
    cv2.drawContours(output, contours, -1, BLUE, CONTOUR_THICKNESS)
    largest = max(contours, key=cv2.contourArea)
    cv2.drawContours(output, [cv2.convexHull(largest)], -1, MAGENTA, 1)
    left, top, width, height = cv2.boundingRect(largest)
    cv2.rectangle(
        output,
        (left, top),
        (left + width, top + height),
        MAGENTA,
        1
    )
    moments = cv2.moments(largest)
    if moments["m00"]:
        center = (
            int(moments["m10"] / moments["m00"]),
            int(moments["m01"] / moments["m00"]),
        )
        cv2.circle(output, center, 4, MAGENTA, -1)
        cv2.drawMarker(output, center, MAGENTA, cv2.MARKER_CROSS, 16, 1)
    return output


def transform_landmarks(ctx: Context) -> MatLike:
    output = ctx.image.copy()
    if cv2.countNonZero(ctx.mask) == 0:
        return output
    left, top, width, height = _mask_bbox(ctx.mask)
    columns = np.unique(
        np.linspace(left, left + width - 1, LANDMARK_COUNT).astype(int)
    )
    for column in columns:
        rows = np.flatnonzero(ctx.mask[:, column])
        if rows.size == 0:
            continue
        for row, color in zip(
            (rows[0], rows[rows.size // 2], rows[-1]),
            (BLUE, ORANGE, MAGENTA),
        ):
            point = (int(column), int(row))
            cv2.circle(output, point, LANDMARK_RADIUS, color, -1)
    return output


def _histogram_series(ctx: Context) -> list[tuple[str, str, np.ndarray]]:
    selected = ctx.mask > 0
    if not selected.any():
        return [
            (label, color, np.empty(0, np.uint8))
            for label, _, color in HISTOGRAM_CHANNELS
        ]
    blue, green, red = cv2.split(ctx.image)
    hsv = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2LAB)
    hue = (hsv[:, :, 0].astype(np.uint16) * 255 // 179).astype(np.uint8)
    channels = {
        "blue": blue,
        "green": green,
        "red": red,
        "lightness": lab[:, :, 0],
        "green_magenta": lab[:, :, 1],
        "blue_yellow": lab[:, :, 2],
        "hue": hue,
        "saturation": hsv[:, :, 1],
        "value": hsv[:, :, 2],
    }
    return [
        (label, color, channels[key][selected])
        for label, key, color in HISTOGRAM_CHANNELS
    ]


def _histogram_figure(ctx: Context) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(6, 4), dpi=100)
    for label, color, data in _histogram_series(ctx):
        counts = np.bincount(data, minlength=256)
        proportions = counts / data.size * 100 if data.size else counts
        axis.plot(
            np.arange(256),
            proportions,
            color=color,
            label=label,
            linewidth=1,
        )
    axis.set_xlim(0, 255)
    axis.set_xlabel("Pixel intensity")
    axis.set_ylabel("Proportion of pixels (%)")
    axis.set_title("Color histogram")
    axis.legend(loc="upper right", fontsize="small")
    figure.tight_layout()
    return figure


def transform_histogram(ctx: Context) -> MatLike:
    figure = _histogram_figure(ctx)
    figure.canvas.draw()
    rgba = np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(figure)
    return cv2.cvtColor(rgba, cv2.COLOR_RGB2BGR)
