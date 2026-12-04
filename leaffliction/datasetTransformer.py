import cv2
import torch
import numpy as np

from collections.abc import Callable
from PIL.Image import Image
from leaffliction.transformations import build_context


class DatasetTransformer:
    def __init__(self, transformers: list[Callable]):
        self.transformers = transformers

    def __call__(self, img: Image):
        if self.transformers == [] or self.transformers is None:
            return img

        out_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        for transformer in self.transformers:
            out_img = transformer(build_context(out_img))
        out_img = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(out_img).permute(2, 0, 1)
