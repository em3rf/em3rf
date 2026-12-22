import argparse
from pathlib import Path

import h5py
import numpy as np
import trimesh
from PIL import Image
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from em3rf.data.utils import are_meshes_connected


def vertex_rgb(mesh, texture):
    if texture is None:
        if not mesh.visual.defined:
            raise ValueError("RGB requested but no colors or texture found")
        visual = (
            mesh.visual.to_color() if mesh.visual.kind == "texture" else mesh.visual
        )
        return visual.vertex_colors[:, :3] / 255.0
    if getattr(mesh.visual, "uv", None) is None:
        raise ValueError(f"Missing mesh UV coordinates for texture {texture}")
    uv = np.clip(mesh.visual.uv.copy(), 0, 1)
    uv[:, 1] = 1 - uv[:, 1]
    with Image.open(texture) as image:
        pixels = np.asarray(image.convert("RGB"))
    x, y = (uv * [pixels.shape[1] - 1, pixels.shape[0] - 1]).astype(int).T
    return pixels[y, x] / 255.0


def write_object(group, files, args, match_faces):
    meshes = [trimesh.load_mesh(path) for path in files]
    n = len(meshes)
    if n < 2 or any(mesh.is_empty for mesh in meshes):
        raise ValueError(f"{group.name}: expected at least two nonempty meshes")
    shared = [np.full(len(mesh.faces), -1, dtype=np.int64) for mesh in meshes]
    graph = np.zeros((n, n), dtype=bool)
    for i, mesh in enumerate(meshes):
        for j in range(i + 1, n):
            connected, left, right = match_faces(mesh, meshes[j])
            graph[i, j] = graph[j, i] = connected
            shared[i][left] = j
            shared[j][right] = i

    order = np.roll(np.argsort([mesh.volume for mesh in meshes])[::-1], -1)
    keep = np.ones(n, dtype=bool)
    masks, removed = [], []
    for _ in range(n - 1):
        for i in order[keep[order]]:
            candidate = keep.copy()
            candidate[i] = False
            if (
                connected_components(
                    graph[candidate][:, candidate], return_labels=False
                )
                == 1
            ):
                keep = candidate
                masks.append(keep)
                removed.append(i)
                break
        else:
            break
    group["removal_masks"] = np.asarray(masks, dtype=bool).reshape(-1, n)
    group["removal_order"] = np.asarray(removed, dtype=np.int64)
    group["pieces_names"] = [p.stem for p in files]
    pieces = group.create_group("pieces", track_order=True)
    for i, (path, mesh) in enumerate(zip(files, meshes)):
        piece = pieces.create_group(str(i))
        for key, value in (
            ("vertices", mesh.vertices),
            ("faces", mesh.faces),
            ("shared_faces", shared[i]),
        ):
            piece.create_dataset(key, data=value, compression="gzip")
        if args.rgb:
            texture = None
            if args.texture_suffix:
                texture = (
                    (args.textures or args.root)
                    / path.parent.relative_to(args.root)
                    / (path.stem + args.texture_suffix)
                )
            piece.create_dataset(
                "colors", data=vertex_rgb(mesh, texture), compression="gzip"
            )
    return sum(np.count_nonzero(labels != -1) for labels in shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--category", required=True)
    parser.add_argument(
        "--splits", type=Path, help="Directory containing train.txt and val.txt"
    )
    parser.add_argument("--extension", choices=["obj", "ply"], default="obj")
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--textures", type=Path)
    parser.add_argument(
        "--texture-suffix", help="For separate images, e.g. _0.png, .png or .jpg"
    )
    args = parser.parse_args()
    if (args.texture_suffix and not args.rgb) or (
        args.textures and not args.texture_suffix
    ):
        parser.error("External textures require --rgb and --texture-suffix")
    convert(args)


def convert(
    args, match_faces=are_meshes_connected, require_labels=False, piece_order=None
):
    splits = args.splits or args.root / "data_split"
    with h5py.File(args.output, "x") as output:
        category = output.create_group(f"data_split/{args.category}")
        counts = {}
        for split in ("train", "val"):
            if piece_order is not None:
                lines = list(piece_order[split])
            else:
                path = splits / f"{args.category}.{split}.txt"
                if not path.exists():
                    path = splits / f"{split}.txt"
                lines = path.read_text().splitlines()
            names = []
            for line in tqdm(lines, desc=split):
                if not line.strip():
                    continue
                folder = args.root / line.strip()
                pattern = f"*.{args.extension}"
                folders = (
                    [folder]
                    if any(folder.glob(pattern))
                    else sorted(
                        d
                        for d in folder.iterdir()
                        if d.is_dir()
                        and d.name.startswith(
                            ("fractured", "mode", "RPobj", "puzzle", "0")
                        )
                    )
                )
                if not folders:
                    raise ValueError(f"No fragment sets in {folder}")
                for directory in folders:
                    name = directory.relative_to(args.root).as_posix()
                    if name not in output:
                        files = sorted(directory.glob(pattern))
                        if piece_order is not None:
                            stems = piece_order[split].get(name)
                            if not stems or sorted(stems) != [p.stem for p in files]:
                                raise ValueError(
                                    f"{name}: fragments differ from reference order"
                                )
                            files = [
                                directory / f"{stem}.{args.extension}" for stem in stems
                            ]
                        counts[name] = write_object(
                            output.create_group(name),
                            files,
                            args,
                            match_faces,
                        )
                    names.append(name)
            category.create_dataset(split, data=names, dtype=h5py.string_dtype())
            if require_labels:
                positives = sum(counts[name] for name in names)
                print(f"{split}: {len(names)} assemblies, {positives} fracture faces")
                if split == "train" and not positives:
                    raise ValueError(
                        "ERROR."
                    )


if __name__ == "__main__":
    main()
