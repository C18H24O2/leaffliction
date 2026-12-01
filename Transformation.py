#!/usr/bin/env python3

import argparse
import sys

import cv2
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv


def load_image(path):
    img, _, _ = pcv.readimage(filename=path)
    return img


def gaussian_blur(img):
    saturation = pcv.rgb2gray_hsv(rgb_img=img, channel="s")
    return pcv.gaussian_blur(img=saturation, ksize=(5, 5))


def display(original, transformed):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[1].imshow(transformed, cmap="gray")
    axes[1].set_title("Gaussian blur")
    plt.tight_layout()
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Display image transformations for a leaf image."
    )
    parser.add_argument("image", help="path to a leaf image")
    return parser.parse_args()


def main():
    args = parse_args()
    pcv.params.debug = None
    try:
        original = load_image(args.image)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    blurred = gaussian_blur(original)
    display(original, blurred)
    return 0


if __name__ == "__main__":
    sys.exit(main())
