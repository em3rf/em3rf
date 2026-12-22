import logging
from typing import List, Literal

import h5py
import numpy as np
import trimesh
from torch.utils.data import Dataset

COLORS = [
    [254, 138, 24],
    [201, 26, 9],
    [35, 120, 65],
    [0, 85, 191],
    [242, 112, 94],
    [252, 151, 172],
    [75, 159, 74],
    [0, 143, 155],
    [245, 205, 47],
    [67, 84, 163],
    [179, 215, 209],
    [199, 210, 60],
    [255, 128, 13],
]


class FragmentBase(Dataset):
    COLORS = COLORS
    use_rgb = False

    def __init__(
        self,
        split: Literal["train", "val", "test"] = "train",
        data_root: str = "data",
        category: str = "everyday",
        min_parts: int = 2,
        max_parts: int = 20,
        num_points_to_sample: int = 8192,
        min_points_per_part: int = 20,
        num_removal: int = 0,
        num_redundancy: int = 0,
        multi_ref: bool = False,
        mesh_sample_strategy: Literal["uniform", "poisson"] = "uniform",
        random_anchor: bool = False,
        center_assembly: bool = False,
    ):
        super().__init__()
        self.split = split
        self.data_root = data_root
        self.category = category
        self.min_parts = min_parts
        self.max_parts = max_parts
        self.num_points_to_sample = num_points_to_sample
        self.min_points_per_part = min_points_per_part
        self.num_removal = num_removal
        self.num_redundancy = num_redundancy
        self.multi_ref = multi_ref
        self.mesh_sample_strategy = mesh_sample_strategy
        self.random_anchor = random_anchor
        self.center_assembly = center_assembly
        self.data_list = self.get_data_list()
        trimesh.util.log.setLevel(logging.ERROR)
        assert not (self.num_removal and self.num_redundancy), (
            "Cannot enable removal and redundancy at the same time"
        )

    def check_fracture_labels(self):
        with h5py.File(self.data_root, "r") as file:
            for name in self.data_list:
                for piece in file[name]["pieces"].values():
                    if "shared_faces" in piece and np.any(
                        piece["shared_faces"][:] >= 0
                    ):
                        return
        raise ValueError(
            f"No positive fracture labels in {self.data_root} ({self.category}/{self.split}). "
            "Use a boundary-annotated HDF5 file for segmentation pretraining."
        )

    def get_data_list(self) -> List[str]:
        """Return the list of data samples."""
        h5_file = h5py.File(self.data_root, "r")
        if self.category == "all":
            everyday_objs = list(h5_file["data_split"]["everyday"][self.split])
            artifact_objs = list(h5_file["data_split"]["artifact"][self.split])
            data_list = everyday_objs + artifact_objs
        else:
            data_list = list(h5_file["data_split"][self.category][self.split])
        data_list = [d.decode("utf-8") for d in data_list]
        filtered_data_list = []
        for item in data_list:
            num_parts = len(h5_file[item]["pieces"])
            if (
                self.min_parts + self.num_removal
                <= num_parts
                <= self.max_parts - self.num_redundancy
                and num_parts > self.num_redundancy
            ):
                filtered_data_list.append(item)
        h5_file.close()
        return filtered_data_list

    def get_meshes(self, name: str) -> List[trimesh.Trimesh]:
        h5_file = h5py.File(self.data_root, "r")
        pieces = h5_file[name]["pieces"].keys()

        meshes = [
            {
                "vertices": np.array(h5_file[name]["pieces"][piece]["vertices"][:]),
                "faces": np.array(h5_file[name]["pieces"][piece]["faces"][:]),
                "color": self.COLORS[idx % len(self.COLORS)],
            }
            for idx, piece in enumerate(pieces)
        ]
        h5_file.close()
        return meshes

    def get_data(self, index: int):
        name = self.data_list[index]

        h5_file = h5py.File(self.data_root, "r")
        pieces = h5_file[name]["pieces"].keys()
        pieces_names = h5_file[name]["pieces_names"][:]
        pieces_names = [pieces_names[int(key)].decode("utf-8") for key in pieces]
        num_parts = len(pieces)
        vertices = [h5_file[name]["pieces"][piece]["vertices"][:] for piece in pieces]
        center = np.zeros(3)
        if self.center_assembly:
            center = sum(v.sum(axis=0, dtype=np.float64) for v in vertices) / sum(
                len(v) for v in vertices
            )
        meshes = [
            trimesh.Trimesh(
                vertices=xyz - center if self.center_assembly else xyz,
                faces=np.array(h5_file[name]["pieces"][piece]["faces"][:]),
                vertex_colors=h5_file[name]["pieces"][piece]["colors"][:]
                if self.use_rgb
                else None,
            )
            for piece, xyz in zip(pieces, vertices, strict=True)
        ]
        del vertices
        meshes_max_scale = 1.0
        for i in range(num_parts):
            extents = meshes[i].extents
            meshes_max_scale = max(meshes_max_scale, max(extents))
        meshes = [mesh.apply_scale(1.0 / meshes_max_scale) for mesh in meshes]

        shared_faces = [
            (
                np.array(h5_file[name]["pieces"][piece]["shared_faces"][:])
                if "shared_faces" in h5_file[name]["pieces"][piece]
                else -np.ones(len(meshes[idx].faces), dtype=np.int64)
            )
            for idx, piece in enumerate(pieces)
        ]

        graph = self.get_graph(shared_faces=shared_faces)

        # Removal to simulate missing part
        removal_pieces = []
        if self.num_removal > 0:
            num_parts -= self.num_removal
            removal_mask = h5_file[name]["removal_masks"][self.num_removal - 1]
            meshes = np.array(meshes)[removal_mask]
            shared_faces = np.array(shared_faces, dtype="object")[removal_mask]

            removal_order = np.array(h5_file[name]["removal_order"][: self.num_removal])
            removal_pieces = list(
                np.array(
                    [name.decode("utf-8") for name in h5_file[name]["pieces_names"]]
                )[removal_order]
            )
            assert len(meshes) == num_parts
            assert len(shared_faces) == num_parts

        # Redundancy to simulate extra part

        redundant_pieces = []
        if self.num_redundancy > 0:
            assert num_parts > self.num_redundancy, (
                "num of parts should greater than num of redundancy"
            )
            redundant_pieces = h5_file[name]["redundant_pieces"][: self.num_redundancy]
            redundant_pieces = [
                f"{p[0].decode('utf-8')}/pieces/{p[1].decode('utf-8')}"
                for p in redundant_pieces
            ]
            redundant_meshes = [
                trimesh.Trimesh(
                    vertices=np.array(h5_file[p]["vertices"][:]),
                    faces=np.array(h5_file[p]["faces"][:]),
                    vertex_colors=h5_file[p]["colors"][:] if self.use_rgb else None,
                )
                for p in redundant_pieces
            ]
            redundant_shared_faces = [
                -np.ones(len(mesh.faces), dtype=np.int64) for mesh in redundant_meshes
            ]

            meshes.extend(redundant_meshes)
            shared_faces.extend(redundant_shared_faces)
            num_parts += self.num_redundancy

        h5_file.close()

        samples = self.sample_points(meshes=meshes, shared_faces=shared_faces)
        pointclouds_gt, pointclouds_normals_gt, fracture_surface_gt = samples[:3]

        data = {
            "index": index,
            "name": name,
            "num_parts": num_parts,
            "pointclouds_gt": pointclouds_gt,
            "pointclouds_normals_gt": pointclouds_normals_gt,
            "fracture_surface_gt": fracture_surface_gt,
            "graph": graph,
            "removal_pieces": ",".join(removal_pieces),
            "redundant_pieces": ",".join(redundant_pieces),
            "pieces": ",".join(pieces_names),
            "mesh_scale": meshes_max_scale,
            "assembly_center": center,
        }

        if self.use_rgb:
            data["pointclouds_colors_gt"] = samples[3]
        return data

    def transform(self, data: dict):
        raise NotImplementedError

    def sample_points(
        self,
        meshes: List[trimesh.Trimesh],
        shared_faces: List[np.ndarray],
    ) -> tuple:
        raise NotImplementedError

    def get_graph(
        self,
        shared_faces: List[np.ndarray],
    ) -> np.ndarray:

        num_parts = len(shared_faces)
        graph = np.zeros((self.max_parts, self.max_parts), dtype=bool)

        for i in range(num_parts):
            for j in range(i + 1, num_parts):
                if j in shared_faces[i]:
                    graph[i, j] = graph[j, i] = 1

        return graph.astype(bool)

    def _pad_data(self, input_data: np.ndarray):
        d = np.array(input_data)
        pad_shape = (self.max_parts,) + tuple(d.shape[1:])
        pad_data = np.zeros(pad_shape, dtype=np.float32)
        pad_data[: d.shape[0]] = d
        return pad_data

    def __getitem__(self, index):
        data = self.get_data(index)
        data = self.transform(data)
        return data

    def __len__(self):
        return len(self.data_list)
