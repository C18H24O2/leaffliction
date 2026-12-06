#!/usr/bin/env python3
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from pathlib import Path

import cv2
import torch
from matplotlib import pyplot as plt

from leaffliction.cnn import CNN
from leaffliction.images import read_image
from leaffliction.preprocess import preprocess


def _parse_cli() -> Namespace:
    arg = ArgumentParser(
        description="CNN predict program",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    arg.add_argument(
        "image_path",
        help="Path to the image to predict",
    )
    arg.add_argument(
        "--model-path",
        help="Path to load the model parameters from",
        type=str,
        default="models/model.pt",
    )

    return arg.parse_args()


def _display(original, transformed, class_name: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8, 4.6))
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original")
    axes[1].imshow(transformed[:, :, :3])
    axes[1].set_title("Transformed")
    for axis in axes:
        axis.axis("off")
    figure.suptitle(f"Class predicted : {class_name}", fontsize=16)
    figure.tight_layout()
    plt.show()


def main():
    args = _parse_cli()

    saved_model = torch.load(args.model_path, map_location="cpu")
    model = CNN(**saved_model["config"])
    model.load_state_dict(saved_model["state"])
    model.eval()
    classes = saved_model["classes"]
    options = saved_model["preprocess"]

    image = read_image(Path(args.image_path))
    transformed = preprocess(image, options["mode"], options["size"])
    X = torch.from_numpy(transformed).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        probabilities = model(X).softmax(dim=1)[0]
    best = int(probabilities.argmax())
    print(f"Predicted class: {classes[best]} ({probabilities[best]:.1%})")

    _display(image, transformed, classes[best])


if __name__ == "__main__":
    main()
