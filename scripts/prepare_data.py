"""Download the four public Fashion-MNIST IDX archives once before opening workers."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request

SOURCE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
DIGESTS = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def prepare(directory, offline=False):
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        path = directory / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(path)
            tmp = directory / (name + ".part")
            with urllib.request.urlopen(SOURCE + name, timeout=120) as source, tmp.open("wb") as dest:
                shutil.copyfileobj(source, dest)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Invalid download: {name}")
            tmp.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"File checksum mismatch: {path}")
        print(f"Verified {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--offline", action="store_true")
    opts = parser.parse_args()
    prepare(opts.data_dir, opts.offline)
