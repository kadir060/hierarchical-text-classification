"""Validate a dataset and optionally run the toy example."""
import argparse
import json
from htc.datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--demo", metavar="SPLIT")
    args = parser.parse_args()
    try:
        data = load_dataset(args.dataset)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if not args.demo:
        print(f"{len(data.documents)} documents, {len(data.nodes)} nodes, splits: {list(data.splits)}")
        return
    if data.metadata["name"] != "toy" or args.demo not in data.splits:
        parser.error("Choose an existing toy split for --demo")
    from htc.methods.example import predict
    for row in data.select(args.demo):
        print(json.dumps({"document_id": row.features.id,
                          "predicted_paths": predict(row.features, data.nodes)}))


if __name__ == "__main__":
    main()
