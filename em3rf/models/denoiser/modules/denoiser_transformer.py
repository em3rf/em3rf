"""
Adapted from puzzlefusion++
https://github.com/eric-zqwang/puzzlefusion-plusplus
"""

import pytorch3d.transforms as p3dt
import torch
import torch.nn as nn
import torch_scatter

from em3rf.models.utils import EmbedderNerf

from .attention import EncoderLayer


class DenoiserTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        embed_dim: int,
        num_layers: int,
        num_heads: int,
        dropout_rate: float,
        trans_out_dim: int,
        rot_out_dim: int,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.trans_out_dim = trans_out_dim
        self.rot_out_dim = rot_out_dim

        self.ref_part_emb = nn.Embedding(2, self.embed_dim)
        self.activation = nn.SiLU()

        num_embeds_ada_norm = 6 * self.embed_dim

        self.transformer_layers = nn.ModuleList(
            [
                EncoderLayer(
                    dim=self.embed_dim,
                    num_attention_heads=self.num_heads,
                    attention_head_dim=self.embed_dim // self.num_heads,
                    dropout=self.dropout_rate,
                    activation_fn="geglu",
                    num_embeds_ada_norm=num_embeds_ada_norm,
                    attention_bias=False,
                    norm_elementwise_affine=True,
                    final_dropout=False,
                )
                for _ in range(self.num_layers)
            ]
        )

        multires = 10
        embed_kwargs = {
            "include_input": True,
            "input_dims": 7,
            "max_freq_log2": multires - 1,
            "num_freqs": multires,
            "log_sampling": True,
            "periodic_fns": [torch.sin, torch.cos],
        }

        embedder_obj = EmbedderNerf(**embed_kwargs)
        self.param_embedding = lambda x, eo=embedder_obj: eo.embed(x)

        embed_pos_kwargs = {
            "include_input": True,
            "input_dims": 3,
            "max_freq_log2": multires - 1,
            "num_freqs": multires,
            "log_sampling": True,
            "periodic_fns": [torch.sin, torch.cos],
        }
        embedder_pos = EmbedderNerf(**embed_pos_kwargs)
        # Pos embedding for positions of points xyz
        self.pos_embedding = lambda x, eo=embedder_pos: eo.embed(x)

        embed_normal_kwargs = {
            "include_input": True,
            "input_dims": 3,
            "max_freq_log2": multires - 1,
            "num_freqs": multires,
            "log_sampling": True,
            "periodic_fns": [torch.sin, torch.cos],
        }
        embedder_normal = EmbedderNerf(**embed_normal_kwargs)
        self.normal_embedding = lambda x, eo=embedder_normal: eo.embed(x)

        embed_scale_kwargs = {
            "include_input": True,
            "input_dims": 1,
            "max_freq_log2": multires - 1,
            "num_freqs": multires,
            "log_sampling": True,
            "periodic_fns": [torch.sin, torch.cos],
        }
        embedder_scale = EmbedderNerf(**embed_scale_kwargs)
        self.scale_embedding = lambda x, eo=embedder_scale: eo.embed(x)

        self.shape_embedding = nn.Linear(
            self.in_dim
            + embedder_scale.out_dim
            + embedder_pos.out_dim
            + embedder_normal.out_dim,
            self.embed_dim,
        )

        self.param_fc = nn.Linear(embedder_obj.out_dim, self.embed_dim)

        self.mlp_out_trans = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.SiLU(),
            nn.Linear(self.embed_dim // 2, self.trans_out_dim),
        )

        self.mlp_out_rot = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim // 2),
            nn.SiLU(),
            nn.Linear(self.embed_dim // 2, self.rot_out_dim),
        )

    def _gen_cond(
        self,
        x,  # (valid_P, 7)
        latent,  # packed fragment features
        scale,  # (valid, 1)
    ):
        rot = x[..., 3:]  # (valid_P, 4)
        rot_broadcasted = rot[latent["batch"]]  # (n_points, 4)

        xyz = latent["coord"]  # (n_points, 3)
        xyz = p3dt.quaternion_apply(rot_broadcasted, xyz)  # (n_points, 3)
        xyz_pos_emb = self.pos_embedding(xyz)  # (n_points, pos_emb_dim=63)

        normal = latent["normal"]
        normal = p3dt.quaternion_apply(rot_broadcasted, normal)
        normal_emb = self.normal_embedding(normal)  # (n_points, normal_emb_dim=63)

        scale_emb = self.scale_embedding(scale)  # (valid_P, scale_emb_dim=21)
        scale_emb = scale_emb[latent["batch"]]  # (n_points, scale_emb_dim=21)

        concat_emb = torch.cat(
            (latent["feat"], xyz_pos_emb, normal_emb, scale_emb), dim=-1
        )  # (n_points, in_dim + scale_emb_dim + pos_emb_dim)
        shape_emb = self.shape_embedding(concat_emb)  # (n_points, embed_dim)

        x_emb = self.param_fc(self.param_embedding(x))  # (valid_P, embed_dim)
        return x_emb, shape_emb

    def _out(self, data_emb):
        trans = self.mlp_out_trans(data_emb)
        rots = self.mlp_out_rot(data_emb)

        return torch.cat([trans, rots], dim=-1)

    def _add_ref_part_emb(
        self,
        x_emb,  # (valid_P, embed_dim)
        ref_part,  # (valid_P,)
    ):

        valid_P = x_emb.shape[0]
        ref_part_emb = self.ref_part_emb.weight[0].repeat(valid_P, 1)
        ref_part_emb[ref_part.to(torch.bool)] = self.ref_part_emb.weight[1]

        x_emb = x_emb + ref_part_emb
        return x_emb

    def forward(
        self,
        x,  # (valid_P, 7)
        timesteps,  # (valid_P,)
        latent,  # packed fragment features
        part_valids,  # (B, P)
        scale,  # (valid_P, 1)
        ref_part,  # (valid_P,)
    ):
        x_emb, shape_emb = self._gen_cond(x, latent, scale)
        x_emb = self._add_ref_part_emb(x_emb, ref_part)
        x_emb = x_emb[latent["batch"]]

        data_emb = x_emb + shape_emb

        self_attn_seqlen = torch.bincount(latent["batch"])  # (valid_P,)
        self_attn_max_seqlen = self_attn_seqlen.max()
        self_attn_cu_seqlens = nn.functional.pad(
            torch.cumsum(self_attn_seqlen, 0), (1, 0)
        ).to(torch.int32)

        points_per_part = torch.zeros_like(part_valids, dtype=self_attn_seqlen.dtype)
        points_per_part[part_valids] = self_attn_seqlen
        global_attn_seqlen = points_per_part.sum(1)
        global_attn_max_seqlen = global_attn_seqlen.max()
        global_attn_cu_seqlens = nn.functional.pad(
            torch.cumsum(global_attn_seqlen, 0), (1, 0)
        ).to(torch.int32)

        for i, layer in enumerate(self.transformer_layers):
            data_emb = layer(
                hidden_states=data_emb,
                timestep=timesteps,
                batch=latent["batch"],
                self_attn_seqlens=self_attn_seqlen,
                self_attn_cu_seqlens=self_attn_cu_seqlens,
                self_attn_max_seqlen=self_attn_max_seqlen,
                global_attn_seqlens=global_attn_seqlen,
                global_attn_cu_seqlens=global_attn_cu_seqlens,
                global_attn_max_seqlen=global_attn_max_seqlen,
            )

        data_emb = torch_scatter.segment_csr(
            data_emb,
            self_attn_cu_seqlens.long(),
            reduce="mean",
        )  

        out_trans_rots = self._out(data_emb)

        return {
            "pred": out_trans_rots,  # (valid_P, 7)
            "graph_pred": None,  # out_graph,
        }
