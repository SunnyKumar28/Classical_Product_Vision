"""Find and label products in one photo with classical computer vision."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


def sample_arg(value):
    try:
        label, point = value.rsplit(':', 1)
        x, y = map(int, point.split(','))
        if not label.strip():
            raise ValueError
        return label.strip(), x, y
    except ValueError:
        raise argparse.ArgumentTypeError('Use LABEL:X,Y, for example bottle:120,80') from None


def colour_masks(hsv, work, original, samples, min_saturation):
    hue, saturation, value = cv2.split(hsv)
    colourful = (saturation >= min_saturation) & (value >= 45)
    if not samples:
        return {
            'Apple': colourful & ((hue <= 6) | (hue >= 166) | ((hue >= 32) & (hue <= 82))),
            'Orange': colourful & (hue >= 7) & (hue <= 29),
        }

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.blur(gray, (9, 9))
    texture = np.sqrt(np.maximum(0, cv2.blur(gray * gray, (9, 9)) - mean * mean))
    labels = {}
    source_hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    for label, x, y in samples:
        if not (0 <= x < original.shape[1] and 0 <= y < original.shape[0]):
            raise ValueError(f'Sample point for {label} is outside the photo')
        patch = source_hsv[max(0, y - 3):y + 4, max(0, x - 3):x + 4]
        if source_hsv[y, x, 1] < 65:
            pixels = patch[(patch[..., 1] < 65) & (patch[..., 2] >= 45), 1:]
            if not len(pixels):
                raise ValueError(f'Pick a visible part of {label}, away from glare or shadows')
            sample_saturation, representative = np.median(pixels, axis=0)
            tolerance = max(28, round(representative * .23))
            saturation_limit = min(65, sample_saturation + 24)
            labels.setdefault(label, []).append(('value', representative, (tolerance, saturation_limit)))
        else:
            # Choose an observed representative hue so red can wrap across 179 and 0.
            coloured_pixels = patch[(patch[..., 1] >= 65) & (patch[..., 2] >= 45)]
            pixels = coloured_pixels[:, 0].astype(np.int16)
            if not len(pixels):
                raise ValueError(f'Pick a visible part of {label}, away from glare or shadows')
            differences = np.abs(pixels[:, None] - pixels)
            representative = pixels[np.argmin(np.minimum(differences, 180 - differences).sum(axis=1))]
            sample_saturation, sample_value = np.median(coloured_pixels[:, 1:], axis=0)
            labels.setdefault(label, []).append(('hue', representative, (sample_saturation, sample_value)))

    hue = hue.astype(np.int16)
    saturation = saturation.astype(np.int16)
    value = value.astype(np.int16)
    # Suppress strong background texture in muted areas across the entire photo.
    textured_background = (texture > 15) & (saturation < 145)
    distances = []
    for samples_for_label in labels.values():
        scores = np.full(hue.shape, np.inf, dtype=np.float32)
        for kind, representative, tolerance in samples_for_label:
            if kind == 'hue':
                offset = np.abs(hue - representative)
                distance = np.minimum(offset, 180 - offset)
                sample_saturation, sample_value = tolerance
                # Browns and greys in the background can share a hue with vivid objects.
                vivid_enough = saturation >= .65 * sample_saturation
                bright_enough = value >= .72 * sample_value
                candidate = np.where(
                    colourful & vivid_enough & bright_enough & (distance <= 12), distance, np.inf
                )
            else:
                tolerance, saturation_limit = tolerance
                lower = max(45, representative - tolerance)
                upper = min(255, representative + tolerance)
                neutral = (saturation < saturation_limit) & (value >= lower) & (value <= upper)
                candidate = np.where(
                    neutral, 13 + np.abs(value - representative) / tolerance, np.inf
                )
            scores = np.minimum(scores, candidate)
        scores[textured_background] = np.inf
        distances.append(scores)
    scores = np.stack(distances)
    best = scores.argmin(axis=0)
    matching = np.isfinite(scores.min(axis=0))
    return {label: matching & (best == index) for index, label in enumerate(labels)}


def split_touching(component):
    """Split round items if their centre peaks are separated by a clear saddle."""
    shape = component.astype(np.uint8)
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Spots and highlights inside an item should not create extra distance peaks.
    cv2.drawContours(shape, contours, -1, 1, cv2.FILLED)
    padded = np.pad(shape, 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    radius = float(distance.max())
    if radius < 2:
        return [component]

    kernel_size = max(3, int(radius * .55) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    maxima = (distance >= cv2.dilate(distance, kernel) - .01) & (distance >= .48 * radius)
    _, peaks, stats, _ = cv2.connectedComponentsWithStats(maxima.astype(np.uint8))
    candidates = []
    for index, (x, y, width, height, _) in enumerate(stats[1:], 1):
        peak = (peaks[y:y + height, x:x + width] == index)
        patch = distance[y:y + height, x:x + width]
        py, px = np.unravel_index(np.argmax(np.where(peak, patch, -1)), patch.shape)
        candidates.append((float(patch[py, px]), x + px, y + py))

    seeds = []
    for strength, x, y in sorted(candidates, reverse=True):
        for other_strength, xx, yy in seeds:
            separation = np.hypot(x - xx, y - yy)
            if separation < .7 * (strength + other_strength):
                break
            xs = np.rint(np.linspace(x, xx, 25)).astype(int)
            ys = np.rint(np.linspace(y, yy, 25)).astype(int)
            if distance[ys, xs].min() >= .84 * min(strength, other_strength):
                break
        else:
            seeds.append((strength, x, y))
    if len(seeds) < 2:
        return [component]

    markers = np.ones(component.shape, np.uint8)
    for _, x, y in seeds:
        markers[y, x] = 0
    _, assignment = cv2.distanceTransformWithLabels(
        markers, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    return [component & (assignment == assignment[y, x]) for _, x, y in seeds]


def suppress_duplicates(candidates):
    """Keep the strongest box when boxes of the same label largely overlap."""
    kept = []
    for label, box, share, score in sorted(candidates, key=lambda item: item[3], reverse=True):
        x1, y1, x2, y2 = box
        area = (x2 - x1 + 1) * (y2 - y1 + 1)
        for other_label, (left, top, right, bottom), _ in kept:
            if label != other_label:
                continue
            overlap_width = max(0, min(x2, right) - max(x1, left) + 1)
            overlap_height = max(0, min(y2, bottom) - max(y1, top) + 1)
            intersection = overlap_width * overlap_height
            other_area = (right - left + 1) * (bottom - top + 1)
            if (intersection > .35 * (area + other_area - intersection)
                    or intersection > .85 * min(area, other_area)):
                break
        else:
            kept.append((label, box, share))
    return sorted(kept, key=lambda item: (item[1][0], item[1][1]))


def detect(image, samples, max_size=960, min_area_fraction=.002, min_saturation=65):
    height, width = image.shape[:2]
    scale = min(1., max_size / max(width, height))
    work = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA) if scale < 1 else image
    hsv = cv2.cvtColor(cv2.GaussianBlur(work, (3, 3), 0), cv2.COLOR_BGR2HSV)
    masks = colour_masks(hsv, work, image, samples, min_saturation)
    minimum = max(16, round(hsv.shape[0] * hsv.shape[1] * min_area_fraction))
    kernel_size = max(3, round(min(hsv.shape[:2]) * .005) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    foreground = np.logical_or.reduce(list(masks.values())).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    _, components, stats, _ = cv2.connectedComponentsWithStats(foreground)

    detections = []
    for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < minimum:
            continue
        crop = np.s_[y:y + h, x:x + w]
        component = components[crop] == index
        for region in split_touching(component):
            if np.count_nonzero(region) < minimum:
                continue
            votes = {label: np.count_nonzero(region & mask[crop]) for label, mask in masks.items()}
            label = max(votes, key=votes.get)
            share = votes[label] / max(1, sum(votes.values()))
            if share < .65:
                label = 'Unclear'
            ys, xs = np.nonzero(region)
            x_scale, y_scale = width / work.shape[1], height / work.shape[0]
            box = (
                round((x + xs.min()) * x_scale), round((y + ys.min()) * y_scale),
                min(width - 1, round((x + xs.max()) * x_scale)),
                min(height - 1, round((y + ys.max()) * y_scale)),
            )
            box_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
            colour_coverage = max(votes.values()) / box_area
            detections.append((label, box, share, colour_coverage))
    return suppress_duplicates(detections)


def write_results(image, detections, output, log):
    annotated = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(.5, min(.85, image.shape[1] / 1250))
    colours = {'Apple': (70, 105, 250), 'Orange': (30, 170, 255), 'Unclear': (210, 210, 210)}
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    for label, (x1, y1, x2, y2), _ in detections:
        colour = colours.get(label, (255, 207, 80))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)

    labels = []
    with log.open('w', newline='') as stream:
        rows = csv.writer(stream)
        rows.writerow(['item', 'label', 'x_min', 'y_min', 'x_max', 'y_max', 'colour_vote_share'])
        for number, (label, (x1, y1, x2, y2), share) in enumerate(detections, 1):
            colour = colours.get(label, (255, 207, 80))
            caption = f'{number}. {label}'
            (w, h), _ = cv2.getTextSize(caption, font, font_scale, 1)
            label_width, label_height = w + 12, h + 10
            left = max(0, min(x1, annotated.shape[1] - label_width))
            options = [y1 - label_height, y2 + 3, y1 - 2 * label_height - 3, y1 + 3]
            positions = [max(0, min(y, annotated.shape[0] - label_height)) for y in options]
            top = next(
                (y for y in positions if not any(
                    left < right and left + label_width > x
                    and y < bottom and y + label_height > old_y
                    for x, old_y, right, bottom in labels
                )),
                positions[0],
            )
            labels.append((left, top, left + label_width, top + label_height))
            cv2.rectangle(annotated, (left, top), (left + label_width, top + label_height), (25, 25, 25), -1)
            cv2.putText(annotated, caption, (left + 6, top + h + 4), font, font_scale, colour, 1, cv2.LINE_AA)
            rows.writerow([number, label, x1, y1, x2, y2, f'{share:.3f}'])
    if not cv2.imwrite(str(output), annotated):
        raise ValueError(f'Could not save {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', type=Path)
    parser.add_argument('--output', type=Path, default=Path('outputs/annotated.jpg'))
    parser.add_argument('--csv', type=Path, default=Path('outputs/detections.csv'))
    parser.add_argument('--sample', type=sample_arg, action='append', default=[],
                        help='Example point on a product in this photo, LABEL:X,Y. Repeat for each product.')
    parser.add_argument('--max-size', type=int, default=960, help='Maximum image dimension used for detection')
    parser.add_argument('--min-area', type=float, default=.002, help='Minimum item area as a fraction of the photo')
    parser.add_argument('--min-saturation', type=int, default=65, help='Minimum colour saturation, from 0 to 255')
    args = parser.parse_args()
    if args.max_size < 32 or not 0 < args.min_area < 1:
        parser.error('--max-size must be at least 32 and --min-area must be between 0 and 1')
    if not 0 <= args.min_saturation <= 255:
        parser.error('--min-saturation must be from 0 to 255')
    if args.output.resolve() == args.photo.resolve() or args.csv.resolve() in (args.photo.resolve(), args.output.resolve()):
        parser.error('Use different paths for the photo, annotated image and CSV')
    image = cv2.imread(str(args.photo))
    if image is None:
        parser.error(f'Cannot read {args.photo}')
    started = perf_counter()
    try:
        detections = detect(image, args.sample, args.max_size, args.min_area, args.min_saturation)
        elapsed_ms = (perf_counter() - started) * 1000
        write_results(image, detections, args.output, args.csv)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    counts = Counter(label for label, _, _ in detections)
    print(f'{len(detections)} items | {dict(counts)} | detection {elapsed_ms:.1f} ms')
    print(f'Annotated image: {args.output}\nDetection boxes: {args.csv}')


if __name__ == '__main__':
    main()
