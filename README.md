# Leaffliction

Find leaf diseases from a photo, with image processing (OpenCV, PlantCV) and a small convolutional neural network (PyTorch).

![Demo](docs/demo.gif)

**99.7 % accuracy** on 1,082 leaf photos that the model never saw during training (8 classes of apple and grape leaves).

## Results

The validation set is 15 % of the original photos, set aside before training. A photo and its augmented copies always stay on the same side of the split, so the model is never tested on a copy of a photo it trained on.

| Class | Accuracy | Correct / total |
| --- | ---: | ---: |
| Apple_Black_rot | 100 % | 93 / 93 |
| Apple_healthy | 100 % | 246 / 246 |
| Apple_rust | 100 % | 41 / 41 |
| Apple_scab | 98.9 % | 93 / 94 |
| Grape_Black_rot | 99.4 % | 176 / 177 |
| Grape_Esca | 99.5 % | 206 / 207 |
| Grape_healthy | 100 % | 63 / 63 |
| Grape_spot | 100 % | 161 / 161 |
| **All** | **99.7 %** | **1,079 / 1,082** |

## How it works

| Step | Script | What it does |
| --- | --- | --- |
| 1. Explore | `Distribution.py` | Shows pie and bar charts of the number of images per class. |
| 2. Balance | `Augmentation.py` | Adds changed copies of the photos (flip, rotate, blur, light, crop, distortion) until every class has the same number of images. |
| 3. Transform | `Transformation.py` | Separates the leaf from the background and finds the diseased areas. Also shows blur, region of interest, shape analysis, pseudo-landmarks and color histograms. |
| 4. Train | `train.py` | Trains the CNN and saves it to `models/model.pt`. |
| 5. Predict | `predict.py` | Gives the disease of one leaf photo and shows what the model received. |

### What the model receives

Each photo becomes a 128 × 128 image with 4 channels:

- channels 1 to 3: the leaf in color, on a white background;
- channel 4: a black and white map of the diseased areas (lesions).

`predict.py` shows this input, with the lesions in red.

### The network

- 4 blocks of convolution, batch normalization, ReLU and max pooling (32, 64, 128 and 256 filters)
- global average pooling, dropout (0.3) and a linear layer for the 8 classes
- 391,240 parameters

Training uses AdamW (learning rate 0.001, cut in half when the validation loss stops going down) and batches of 64 images. It stops when the validation loss has not improved for 20 epochs (at most 100 epochs), and keeps the best weights.

## Requirements

- [uv](https://docs.astral.sh/uv/): it installs Python 3.13 and all the dependencies listed in `pyproject.toml`.

## Getting started

```sh
git clone https://github.com/C18H24O2/leaffliction.git
cd leaffliction
uv sync
```

### Try the trained model

Download the model and the dataset from the [latest release](https://github.com/C18H24O2/leaffliction/releases/latest):

```sh
curl -L --create-dirs -o models/model.pt https://github.com/C18H24O2/leaffliction/releases/latest/download/model.pt
curl -LO https://github.com/C18H24O2/leaffliction/releases/latest/download/leaves.zip
unzip leaves.zip   # creates images/

uv run predict.py "images/Apple_rust/image (269).JPG"
# Predicted class: Apple_rust (99.9%)
```

This photo is in the validation set: the model never saw it during training.

### Run the full pipeline

```sh
uv run Distribution.py images/
uv run Augmentation.py "images/Apple_scab/image (1).JPG"   # show the 6 augmentations of one photo
uv run Augmentation.py images/                              # write the balanced dataset to augmented_directory/
uv run Distribution.py augmented_directory/
uv run Transformation.py "images/Grape_Esca/image (1085).JPG"
uv run Transformation.py --src images/Apple_scab --dst transformed/ --mask
uv run train.py augmented_directory/
uv run predict.py "images/Apple_rust/image (269).JPG"
```

Every script has a `--help` option.

## Project structure

```
.
├── Distribution.py         # 1. class charts
├── Augmentation.py         # 2. balance the dataset
├── Transformation.py       # 3. image transformations
├── train.py                # 4. train the CNN
├── predict.py              # 5. predict one photo
├── leaffliction/           # shared code
│   ├── cnn.py              # the CNN
│   ├── dataset.py          # load photos as tensors
│   ├── display.py          # window size
│   ├── images.py           # read, write and list images
│   ├── preprocess.py       # photo -> model input (mask + lesion channel)
│   ├── splits.py           # train / validation split
│   └── transformations.py  # leaf mask, lesions and PlantCV transformations
├── docs/demo.gif
├── flake.nix               # Nix dev shell
└── signature.txt           # SHA-1 of the dataset archive (42 project rule)
```

## Authors

- dyn ([@qtdyn](https://github.com/qtdyn))
- Jordan Sauvain ([@cjsauvain](https://github.com/cjsauvain))

A project from the [42 school](https://www.42network.org/) curriculum.

## License

This project is licensed under the [ISC License](./LICENSE).