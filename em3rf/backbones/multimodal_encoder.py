import torch
import torch.nn as nn
import torch.nn.functional as F

from em3rf.backbones.color_encoder import ColorEncoder

from .vn_transformer import VNTransformer


class LearnedGeometricProjection(nn.Module):
    def __init__(self, dim, v_dim):
        super().__init__()
        self.ref_vectors = nn.Parameter(torch.randn(dim, v_dim))
        nn.init.xavier_uniform_(self.ref_vectors)

    def forward(self, x):

        ref = F.normalize(self.ref_vectors, dim=-1)
        return (x * ref).sum(dim=-1)


class GeometryEncoder(nn.Module):
    def __init__(self, dim=64, depth=4, dim_feat=6, **kwargs):
        super().__init__()
        self.vn = VNTransformer(
            dim=dim,
            depth=depth,
            dim_feat=dim_feat,
            dim_head=64,
            heads=8,
            reduce_dim_out=False,
        )
        self.dim = dim

        self.project_to_scalar = LearnedGeometricProjection(dim, dim_feat)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
            if m.weight.ndim >= 2:
                nn.init.xavier_uniform_(m.weight)

    def forward(self, data_dict):
        coords = data_dict["coord"]
        feat = data_dict["feat"]
        offsets = data_dict["offset"]
        device = coords.device

        input_normals = feat[:, 3:]

        start_idx = 0
        list_coords, list_feats = [], []
        for end_idx in offsets:
            list_coords.append(coords[start_idx:end_idx])
            list_feats.append(feat[start_idx:end_idx])
            start_idx = end_idx

        padded_coords = torch.nn.utils.rnn.pad_sequence(list_coords, batch_first=True)
        padded_feats = torch.nn.utils.rnn.pad_sequence(list_feats, batch_first=True)
        mask = torch.nn.utils.rnn.pad_sequence(
            [torch.ones(len(c), device=device) for c in list_coords], batch_first=True
        ).bool()

        with torch.amp.autocast("cuda", enabled=False):
            coors_out, feats_out = self.vn(
                padded_coords.float(), feats=padded_feats.float(), mask=mask
            )

            scalar_feats = self.project_to_scalar(feats_out)

        packed_feats = []
        target_dtype = feat.dtype
        for i, end_idx in enumerate(offsets):
            actual_len = end_idx - (offsets[i - 1] if i > 0 else 0)
            packed_feats.append(scalar_feats[i, :actual_len].to(target_dtype))

        final_feats = torch.cat(packed_feats, dim=0)

        point_obj = {
            "feat": final_feats, 
            "coord": coords,
            "normal": input_normals,
            "batch": torch.cat(
                [
                    torch.full(
                        (offsets[i] - (offsets[i - 1] if i > 0 else 0),),
                        i,
                        device=device,
                    )
                    for i in range(len(offsets))
                ]
            ),
        }

        return None, point_obj


class MultimodalEncoder(nn.Module):
    def __init__(self, vn_32_cfg, vn_64_cfg, color_cfg):
        super().__init__()
        self.vn_geom_only = GeometryEncoder(**vn_64_cfg)
        self.vn_fusion = GeometryEncoder(**vn_32_cfg)

        self.color_encoder = ColorEncoder(**color_cfg)

    def forward(self, data_dict):
        color_data = data_dict.get("color")

        if color_data is not None:
            _, point_geo = self.vn_fusion(data_dict)
            geo_feats = point_geo["feat"]  # (N_sum, 32)

            color_feats = self.color_encoder(
                color_data, data_dict["offset"], data_dict["coord"].device
            )

            final_feats = torch.cat([geo_feats, color_feats], dim=-1)  # (N_sum, 64)
            point_geo["feat"] = final_feats
            return None, point_geo
        else:
            return self.vn_geom_only(data_dict)
