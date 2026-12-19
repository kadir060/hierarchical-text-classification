"""Convert the HiEPS wos evaluation release."""
from pathlib import Path

from htc.adapters import _hieps

CHECKSUMS = {
    "WOS_id2info.pkl": "8ff629f42f1435079659b13d3ae7178ef1f89c35399d9a78476476613a85328b",
    "WOS_id2label.pkl": "d6e908aacb81d10559cdf4e6db35f949b0a5c58ae67bcef1fdc4e10ca94d6c9f",
    "WOS_id2path.pkl": "35e42d3d7cc6205e4660bb4d7a3ff3b6ea67a457924d2239a0fdaffbdf56b681",
    "WOS_layer2ids.pkl": "704fa0c224d2ab91779c9f15a9c6f3337869049b0c612f73c6ddc955a79dedf5",
    "eval5k.csv": "55006cd45fe1a83098aa4745da1292501738a3a8f4b5c212ec25dadb3b1aa85e",
}


def convert(source: Path, output: Path):
    return _hieps.convert(source, output, "wos", CHECKSUMS,
                          (4698, [7, 134]), "academic", "abstract")


if __name__ == "__main__":
    _hieps.cli("wos", convert)
