import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=False)
    version = checkpoint.get("pytorch-lightning_version")
    if version is None:
        import lightning

        version = lightning.__version__

    with args.output.open("xb") as stream:
        torch.save(
            {
                "state_dict": dict(checkpoint["state_dict"]),
                "pytorch-lightning_version": version,
            },
            stream,
        )


if __name__ == "__main__":
    main()
