"""Convert the HiEPS dbpedia evaluation release."""
from pathlib import Path

from htc.adapters import _hieps

CHECKSUMS = {
    "DBPEDIA_id2info.pkl": "ea18b45e839c1e323becd8da8e1c77a2be1dd7c8899b877d52c13e22aa316cb4",
    "DBPEDIA_id2label.pkl": "7aa9bff8ac3ccceb73623b0d32fcf668bfb2ab2578f28f6ade9d4672f7440705",
    "DBPEDIA_id2path.pkl": "0e2ca61325c937db90e679dd3c40651eed3f9ea59a11841904f90606710a9e4a",
    "DBPEDIA_layer2ids.pkl": "a7a8eb4d08dad88e6fb3630a338c5b7331db4ab0ae60cf5a42363bc18d262d49",
    "eval5k.csv": "674010a76e5175c6e54dd9219c0732dbde6438ef00732ba46ee4c06eeae6d5ff",
}


def convert(source: Path, output: Path):
    return _hieps.convert(source, output, "dbpedia", CHECKSUMS,
                          (5000, [9, 70, 219]), "encyclopedia", "article")


if __name__ == "__main__":
    _hieps.cli("dbpedia", convert)
