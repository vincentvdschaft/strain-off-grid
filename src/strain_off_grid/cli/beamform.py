import argparse

import keras
import zea
from imagelib import Image, LimitsND


def main():
    args = _parse_args()
    with zea.File(args.input_file, "r") as input_file:
        data = input_file.data.raw_data[:]
        parameters = input_file.load_parameters()

    images = beamform(data, parameters)
    images.save(args.output_file)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Beamform to file")
    parser.add_argument("input_file", type=str, help="Input file path")
    parser.add_argument("output_file", type=str, help="Output file path")
    return parser.parse_args()


def beamform(raw_data, parameters) -> Image:
    pipeline = zea.Pipeline.from_default()
    parameters.xlims = (-50e-3, 50e-3)
    parameters.zlims = (0e-3, 90e-3)
    parameters.f_number = 0.25
    inputs = pipeline.prepare_parameters(parameters)

    images = pipeline(data=raw_data, **inputs)["data"]
    images = keras.ops.convert_to_numpy(images)

    limits = LimitsND(((0, images.shape[0]), parameters["zlims"], parameters["xlims"]))
    return Image(images, limits=limits)
