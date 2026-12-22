"""Prepare colored RePAIR assemblies with distance-based fracture labels."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from prepare_data import convert


def match_repair_faces(mesh_a, mesh_b, threshold=0.4):
    low_a, high_a = mesh_a.bounds
    low_b, high_b = mesh_b.bounds
    if np.any(high_a + threshold < low_b) or np.any(high_b + threshold < low_a):
        return (
            False,
            np.zeros(len(mesh_a.faces), bool),
            np.zeros(len(mesh_b.faces), bool),
        )

    a = mesh_a.vertices.round(5)
    b = mesh_b.vertices.round(5)
    near_a = cKDTree(b).query(a, distance_upper_bound=threshold)[0] < threshold
    near_b = cKDTree(a).query(b, distance_upper_bound=threshold)[0] < threshold
    return (
        bool(near_a.any() or near_b.any()),
        near_a[mesh_a.faces].all(axis=1),
        near_b[mesh_b.faces].all(axis=1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="mesh root containing fresco/")
    parser.add_argument("output", type=Path, help="New HDF5 file")
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument(
        "--reference-order",
        action="store_true",
        help="Use the bundled RePAIR split and fragment order instead of split files",
    )
    parser.add_argument(
        "--texture-suffix",
        default=".png",
        help="Texture filename suffix after the OBJ stem",
    )
    parser.add_argument(
        "--textures", type=Path, help="Mirrored texture root (default: mesh root)"
    )
    splits.add_argument(
        "--splits", type=Path, help="Split directory (default: ROOT/data_split)"
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.4,
        help="Raw mesh units (default: 0.4)",
    )
    parser.set_defaults(category="fresco", extension="obj", rgb=True)
    args = parser.parse_args()
    if not np.isfinite(args.distance_threshold) or args.distance_threshold <= 0:
        parser.error("--distance-threshold must be finite and positive")
    match = partial(match_repair_faces, threshold=args.distance_threshold)
    order = None
    if args.reference_order:
        reference = Path(__file__).parent / "configs" / "data_split.json"
        order = json.loads(reference.read_text())
    convert(args, match_faces=match, require_labels=True, piece_order=order)


if __name__ == "__main__":
    main()
