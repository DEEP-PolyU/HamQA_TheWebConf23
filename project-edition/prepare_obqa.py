"""Optional compact OpenBookQA example. Download only when explicitly requested."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from preprocess import prepare

SOURCES = {
    "OpenBookQA-V1-Sep2018.zip": (
        "https://ai2-public-datasets.s3.amazonaws.com/open-book-qa/OpenBookQA-V1-Sep2018.zip",
        "82368cf05df2e3b309c17d162e10b888b4d768fad6e171e0a041954c8553be46"),
    "train100k.txt.gz": (
        "https://home.ttic.edu/~kgimpel/comsense_resources/train100k.txt.gz",
        "a44a27fc0c6f5d4a426a935cdb6c02c101efba69f34346b0b627ee7c7d17a64e"),
}


def obtain(raw, download):
    for name, (url, digest) in SOURCES.items():
        path = raw / name
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Place {name} in {raw} or pass --download after checking source terms.")
            with urlopen(url, timeout=60) as response:
                if not response.url.startswith("https://"):
                    raise ValueError(f"Insecure redirect for {url}")
                data = response.read(10_000_001)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected data from {url}. No new file written.")
            raw.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/obqa"))
    parser.add_argument("--download", action="store_true", help="Download two missing files from the original publishers")
    args = parser.parse_args()
    obtain(args.raw, args.download)
    with TemporaryDirectory() as work, ZipFile(args.raw / "OpenBookQA-V1-Sep2018.zip") as archive:
        for split in ("train", "dev", "test"):
            file = Path(work) / f"{split}.jsonl"
            file.write_bytes(archive.read("OpenBookQA-V1-Sep2018/Data/Main/" + file.name))
            prepare(file, args.output / file.name, conceptnet=args.raw / "train100k.txt.gz")


if __name__ == "__main__":
    main()
