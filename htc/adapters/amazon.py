"""Convert the HiEPS amazon evaluation release."""
from pathlib import Path

from htc.adapters import _hieps

CHECKSUMS = {
    "AMAZON_id2info.pkl": "4990d255ede812ec7bbb7182e8d10805c066c7a9746762d2a67973e5643f006a",
    "AMAZON_id2label.pkl": "a36b6dd20fcb9cbe92bde07ec6544f436aff96cfeb066b8a68d6709750ef5e0a",
    "AMAZON_id2paths.pkl": "ff89afcb0017c45e3eed42123ea2e44fdab33a4ac5e01860eefaad553e2b0b6d",
    "AMAZON_layer2ids.pkl": "3856420edc994f39e2aac414dd9d1b57de28ef120e60b6e0cb52a76ee4bcc4a8",
    "eval5k.csv": "45e9c09c358d9db977fd1f1344601be6e3f1ab293b6408e7bb1041618ff58def",
}


def convert(source: Path, output: Path):
    return _hieps.convert(source, output, "amazon", CHECKSUMS,
                          (5000, [6, 64, 472]), "ecommerce", "review")


if __name__ == "__main__":
    _hieps.cli("amazon", convert)
