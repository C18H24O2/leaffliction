import argparse
from argparse import ArgumentDefaultsHelpFormatter, Namespace


def parse_cli() -> Namespace:
    arg = argparse.ArgumentParser(
        formatter_class=ArgumentDefaultsHelpFormatter
    )

    arg.add_argument(
        "--images-dir",
        help="Path to the directory containing leaf images.",
        default="./images"
    )

    return arg.parse_args()
