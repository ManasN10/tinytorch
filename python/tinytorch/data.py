"""Downloads for the examples. Every file is checked against a known SHA-256."""

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

FOLDER = Path("data")

_MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_MNIST = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",  # noqa: E501
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",  # noqa: E501
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}

_SHAKESPEARE = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
)


def download(url: str, sha256: str, folder: Path = FOLDER) -> Path:
    """Fetch a file once. A download that was cut off never takes the final name."""
    path = folder / url.rsplit("/", 1)[-1]
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.rename(path)
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != sha256:
        raise ValueError(f"{path} has checksum {found}, expected {sha256}. Delete it and retry")
    return path


def mnist() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Training images and labels, then test images and labels, as bytes."""
    arrays = []
    for name, sha256 in _MNIST.items():
        raw = gzip.decompress(download(_MNIST_URL + name, sha256).read_bytes())
        ndim = raw[3]  # the header is a magic number, then one 4-byte size per dimension
        shape = np.frombuffer(raw, ">i4", ndim, 4)
        arrays.append(np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape))
    return arrays[0], arrays[1], arrays[2], arrays[3]


def shakespeare() -> str:
    """About a million characters from the plays, which are in the public domain."""
    return download(*_SHAKESPEARE).read_text()
