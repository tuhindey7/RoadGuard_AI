"""Verified public inputs. Only fetch the external evaluation set on request."""

import argparse
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Source:
    ref: str
    version: int
    digest: str

    @property
    def url(self):
        return f"https://api.kaggle.com/v1/datasets/download/{self.ref}?datasetVersionNumber={self.version}"


SOURCES = {
    "rddindia": Source(
        "vidishbijalwan/rdd2022-india-pothole-d40",
        1,
        "a5269abc6ec2bd34139b8b8397c87efb4863626e6a05a216e96e312a5d4d2876",
    ),
    "road-damage": Source(
        "lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes",
        4,
        "67aa8129101ae926ab89fa8b981e292d95c433c4da65d8d6531f451daa31ff82",
    ),
    "dashcam": Source(
        "mukul2427/pothole-detection-dashcam-dataset",
        1,
        "f819a7b392f7a59611c69b12ab2668262a9aaba5a05904d66107bd85373c9d89",
    ),
    "mwpd": Source(
        "jocelyndumlao/multi-weather-pothole-detection-mwpd",
        1,
        "9e288b04e4678dc135539a21ef1bc3e6f473d05bf923ccf45d3c984012ba7b10",
    ),
    "seg": Source(
        "farzadnekouei/pothole-image-segmentation-dataset",
        2,
        "5f637c1bba3787629b836ce5f49d177104de2cfa96a67dc869cab7c1f140faf1",
    ),
}
ZAMBIA = Source(
    "lightonphiri/zambian-dashcam-pothole-evaluation-set",
    1,
    "388797f1ce01a44af4f6a6462d48c508cc55f954bd390451c295532ba96cab7d",
)
WEATHER = Source(
    "lauraparejaprieto/weather-adverse-road-defect-semantic-segmentation",
    3,
    "6593702309c1bf443d72cb3f6a763b0267eb75fa3ea2ea7489c904e932104fe8",
)
MADRAS = Source(
    "haseebarani/indian-road-pothole-v2-yolov8",
    1,
    "86bc3d8fa6787c9573b5152948c5868b0c4feaabd0ecebadd2fc224413ca87f2",
)
# The official 13.26 GB RDD2022 file stores each country as an uncompressed
# nested ZIP. Use the exact byte ranges of the two ZIP members we need.
RDD_URL = "https://ndownloader.figshare.com/files/38030910"
RDD = {
    "official-India": (
        609341079,
        526709145,
        "28eab0aa85638855e1907e63b175be2305a0accd018c54603037d3fb8cab963a",
    ),
    "official-Japan": (
        1136050271,
        1072598857,
        "76efe7acb4642da283891611670dac7e8866a1b1dd145b8a1540fd440b1328f7",
    ),
}
BASE_URL = (
    "https://huggingface.co/Ultralytics/YOLO26/resolve/"
    "070ac3c51435984d992ba92eb3f234daf4e4500d/yolo26n.pt"
)
BASE_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
MOBILE_SHA = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
COCO_SHA = "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"
PANOPTIC_SHA = "95cb38f11a1f163062eebc93c8803330de88b99e6bca8dce2018d907163494c3"


def verify(path: Path, expected: str):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{path} has SHA-256 {actual}, expected {expected}")


def fetch(path: Path, url: str, expected: str, *, region=None):
    if path.is_file():
        verify(path, expected)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            request = Request(url)
            if region:
                start, length = region
                request.add_header("Range", f"bytes={start}-{start + length - 1}")
            with urlopen(request, timeout=120) as response, tmp.open("wb") as dest:
                if region and response.status != 206:
                    raise ValueError(f"Server did not return a byte range for {path}")
                total = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                while chunk := response.read(1024 * 1024):
                    dest.write(chunk)
                    downloaded += len(chunk)
                    if downloaded % (64 * 1024 * 1024) == 0:
                        progress = f" ({downloaded / total:.0%})" if total else ""
                        print(f"{path.name} {downloaded // 2**20} MiB{progress}", flush=True)
            verify(tmp, expected)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print("Verified", path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--photo", action="store_true", help="Add the photo classifier inputs")
    parser.add_argument("--refine", action="store_true", help="Add the second-stage training data")
    parser.add_argument(
        "--external", action="store_true", help="Also download Zambia and weather test sets"
    )
    args = parser.parse_args()
    fetch(args.root / "weights/yolo26n.pt", BASE_URL, BASE_SHA)
    for key, source in SOURCES.items():
        fetch(args.root / f"data/{key}.zip", source.url, source.digest)
    if args.refine:
        fetch(args.root / "data/indian-pothole.zip", MADRAS.url, MADRAS.digest)
        for key, (offset, size, digest) in RDD.items():
            fetch(args.root / f"data/{key}.zip", RDD_URL, digest, region=(offset, size))
    if args.external:
        fetch(args.root / "data/zambia.zip", ZAMBIA.url, ZAMBIA.digest)
        fetch(args.root / "data/weather-eval.zip", WEATHER.url, WEATHER.digest)
    if args.photo:
        fetch(
            args.root / "weights/mobilenet_v3_large-5c1a4163.pth",
            "https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth",
            MOBILE_SHA,
        )
        fetch(
            args.root / "data/val2017.zip",
            "https://images.cocodataset.org/zips/val2017.zip",
            COCO_SHA,
        )
        # Compressed JSON only, without the 860 MB of panoptic masks.
        fetch(
            args.root / "data/panoptic_val2017.deflate",
            "https://images.cocodataset.org/annotations/panoptic_annotations_trainval2017.zip",
            PANOPTIC_SHA,
            region=(828857251, 1316773),
        )


if __name__ == "__main__":
    main()
