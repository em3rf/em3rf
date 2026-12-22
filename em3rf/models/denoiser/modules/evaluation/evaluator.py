import pytorch3d.transforms as p3dt
import torch
import torch_scatter
from pytorch3d.loss.chamfer import chamfer_distance

from .transform import (
    quaternion_to_euler,
    transform_pc,
)


def _valid_mean(loss_per_part, valids):
    nan_mask = torch.isnan(loss_per_part)
    loss_per_part[nan_mask] = 0.0
    valids = valids.float().detach()
    loss_per_data = (loss_per_part * valids).sum(1) / valids.sum(1)
    return loss_per_data


def trans_metrics(trans1, trans2, valids, metric):
    assert metric in ["mse", "rmse", "mae"]
    if metric == "mse":
        metric_per_data = (trans1 - trans2).pow(2).mean(dim=-1)  # [B, P]
    elif metric == "rmse":
        metric_per_data = (trans1 - trans2).pow(2).mean(dim=-1) ** 0.5
    else:
        metric_per_data = (trans1 - trans2).abs().mean(dim=-1)
    metric_per_data = _valid_mean(metric_per_data, valids)
    return metric_per_data


@torch.no_grad()
def rot_metrics(rot1, rot2, valids, metric):
    assert metric in ["mse", "rmse", "mae"]
    deg1 = quaternion_to_euler(rot1, to_degree=True)  # [B, P, 3]
    deg2 = quaternion_to_euler(rot2, to_degree=True)

    diff1 = (deg1 - deg2).abs()
    diff2 = 360.0 - (deg1 - deg2).abs()
    diff = torch.minimum(diff1, diff2)
    if metric == "mse":
        metric_per_data = diff.pow(2).mean(dim=-1)  # [B, P]
    elif metric == "rmse":
        metric_per_data = diff.pow(2).mean(dim=-1) ** 0.5
    else:
        metric_per_data = diff.abs().mean(dim=-1)
    metric_per_data = _valid_mean(metric_per_data, valids)
    return metric_per_data


@torch.no_grad()
def calc_part_acc(pts, trans1, trans2, rot1, rot2, valids):
    B, P = pts.shape[:2]

    pts1 = transform_pc(trans1, rot1, pts)  # [B, P, N, 3]
    pts2 = transform_pc(trans2, rot2, pts)

    pts1 = pts1.flatten(0, 1)  # [B*P, N, 3]
    pts2 = pts2.flatten(0, 1)
    loss_per_data, _ = chamfer_distance(
        x=pts1,
        y=pts2,
        single_directional=False,
        point_reduction="mean",
        batch_reduction=None,
    )  # [B*P, N]
    loss_per_data = loss_per_data.view(B, P).type_as(pts)

    thre = 0.01
    acc_per_part = (loss_per_data < thre) & (valids == 1)
    acc = acc_per_part.sum(-1) / (valids == 1).sum(-1)
    return acc, acc_per_part, loss_per_data


@torch.no_grad()
def calc_part_acc_weighted(
    pts: torch.Tensor,  # [B, N_sum, 3]
    gt_trans: torch.Tensor,  # [valid_P, 3]
    gt_rots: torch.Tensor,  # [valid_P, 4]
    pred_trans: torch.Tensor,  # [valid_P, 3]
    pred_rots: torch.Tensor,  # [valid_P, 4]
    points_per_part: torch.Tensor,  # [B, P]
    part_valids: torch.Tensor,  # [B, P]
    part_valids_wo_redundancy: torch.Tensor,  # [B, P]
):
    B, P = part_valids.shape
    points_per_valid_part = points_per_part[part_valids]
    gt_trans_point = gt_trans.repeat_interleave(
        points_per_valid_part, dim=0
    )  # (B*N_sum, 3)
    gt_rots_point = gt_rots.repeat_interleave(points_per_valid_part, dim=0)
    pred_trans_point = pred_trans.repeat_interleave(points_per_valid_part, dim=0)
    pred_rots_point = pred_rots.repeat_interleave(points_per_valid_part, dim=0)
    pts_gt = (
        p3dt.quaternion_apply(gt_rots_point, pts.view(-1, 3)) + gt_trans_point
    ).detach()  # (B*N_sum, 3)
    pts_pred = (
        p3dt.quaternion_apply(pred_rots_point, pts.view(-1, 3)) + pred_trans_point
    ).detach()  # (B*N_sum, 3)

    N_max = points_per_valid_part.max()
    valid_P = points_per_valid_part.shape[0]
    pts_gt_padded = torch.zeros(valid_P, N_max, 3, device=pts.device)
    pts_pred_padded = torch.zeros(valid_P, N_max, 3, device=pts.device)

    row_idx = torch.arange(valid_P, device=pts.device).unsqueeze(1).expand(-1, N_max)
    col_idx = torch.arange(N_max, device=pts.device).unsqueeze(0).expand(valid_P, -1)
    mask = col_idx < points_per_valid_part.unsqueeze(1)
    source_idx = torch.arange(pts_gt.shape[0], device=pts.device)
    pts_gt_padded[row_idx[mask], col_idx[mask]] = pts_gt[source_idx]
    pts_pred_padded[row_idx[mask], col_idx[mask]] = pts_pred[source_idx]

    shape_cd, _ = chamfer_distance(
        x=pts_gt_padded,
        y=pts_pred_padded,
        x_lengths=points_per_valid_part,
        y_lengths=points_per_valid_part,
        single_directional=False,
        point_reduction="mean",
        batch_reduction=None,
    )  # (valid_P,)

    threshold = 0.01
    acc_per_part = (shape_cd < threshold).float()

    acc_per_part_padded = torch.zeros(B, P, device=part_valids.device)
    acc_per_part_padded[part_valids] = acc_per_part
    acc_per_part_padded[~part_valids_wo_redundancy] = 0.0
    acc_per_data = acc_per_part_padded.sum(-1) / part_valids_wo_redundancy.sum(-1)

    return acc_per_data


@torch.no_grad()
def calc_shape_cd(pts, trans1, trans2, rot1, rot2, valids):
    B, P, N, _ = pts.shape

    valid_mask = valids[..., None, None]  # [B, P, 1, 1]

    pts = pts.detach().clone()

    pts = pts.masked_fill(valid_mask == 0, 1e3)

    pts1 = transform_pc(trans1, rot1, pts)  # [B, P, N, 3]
    pts2 = transform_pc(trans2, rot2, pts)

    shape1 = pts1.flatten(1, 2)
    shape2 = pts2.flatten(1, 2)

    shape_cd, _ = chamfer_distance(
        x=shape1,
        y=shape2,
        single_directional=False,
        point_reduction=None,
        batch_reduction=None,
    )
    shape_cd = shape_cd[0] + shape_cd[1]

    shape_cd = shape_cd.view(B, P, N).mean(-1)
    shape_cd = _valid_mean(shape_cd, valids)

    return shape_cd


def calc_shape_cd_weighted(
    pts: torch.Tensor,  # [B, N_sum, 3]
    gt_trans: torch.Tensor,  # [valid_P, 3]
    gt_rots: torch.Tensor,  # [valid_P, 4]
    pred_trans: torch.Tensor,  # [valid_P, 3]
    pred_rots: torch.Tensor,  # [valid_P, 4]
    points_per_part: torch.Tensor,  # [B, P]
    part_valids: torch.Tensor,  # [B, P]
    part_valids_wo_redundancy: torch.Tensor,  # [B, P]
):
    B, N_sum, _ = pts.shape
    points_per_valid_part = points_per_part[part_valids]
    gt_trans_point = gt_trans.repeat_interleave(
        points_per_valid_part, dim=0
    )  # (B*N_sum, 3)
    gt_rots_point = gt_rots.repeat_interleave(points_per_valid_part, dim=0)
    pred_trans_point = pred_trans.repeat_interleave(points_per_valid_part, dim=0)
    pred_rots_point = pred_rots.repeat_interleave(points_per_valid_part, dim=0)

    pts_gt = (
        p3dt.quaternion_apply(gt_rots_point, pts.view(-1, 3)) + gt_trans_point
    ).detach()  # (B*N_sum, 3)
    pts_pred = (
        p3dt.quaternion_apply(pred_rots_point, pts.view(-1, 3)) + pred_trans_point
    ).detach()  # (B*N_sum, 3)

    if (part_valids_wo_redundancy != part_valids).any():
        redundancy_parts_mask = part_valids & ~part_valids_wo_redundancy  # (B, P)
        redundancy_parts_mask = redundancy_parts_mask[part_valids]  # (valid_P,)
        redundancy_parts_points_mask = redundancy_parts_mask.repeat_interleave(
            points_per_valid_part, dim=0
        )
        pts_gt[redundancy_parts_points_mask] = 1e3
        pts_pred[redundancy_parts_points_mask] = 1e3

    pts_gt = pts_gt.view(B, N_sum, -1)
    pts_pred = pts_pred.view(B, N_sum, -1)

    shape_cd, _ = chamfer_distance(
        x=pts_gt,
        y=pts_pred,
        single_directional=False,
        point_reduction=None,
        batch_reduction=None,
    )
    shape_cd = shape_cd[0] + shape_cd[1]  # (B, N_sum)
    offset = torch.cat(
        [
            torch.zeros((B, 1), device=points_per_part.device),
            points_per_part.cumsum(-1),  # (B, P)
        ],
        dim=-1,
    ).long()
    shape_cd = torch_scatter.segment_csr(
        src=shape_cd,
        indptr=offset,
        reduce="mean",
    )  # (B, P)

    shape_cd = _valid_mean(shape_cd, part_valids_wo_redundancy)

    return shape_cd


import torch
from pytorch3d.ops import knn_points


@torch.no_grad()
def calc_qpos_anchor_aligned(
    pts: torch.Tensor,  # [B, N_sum, 3]
    gt_trans: torch.Tensor,  # [valid_P, 3]
    gt_rots: torch.Tensor,  # [valid_P, 4]
    pred_trans: torch.Tensor,  # [valid_P, 3]
    pred_rots: torch.Tensor,  # [valid_P, 4]
    points_per_part: torch.Tensor,  # [B, P]
    part_valids: torch.Tensor,  # [B, P]
) -> torch.Tensor:
    B, P = part_valids.shape
    Q_pos_per_batch = []

    offset = torch.cat(
        [
            torch.zeros((1,), dtype=torch.long, device=pts.device),
            part_valids.sum(-1).cumsum(0),
        ]
    )

    for b in range(B):
        valid_idx = part_valids[b].nonzero(as_tuple=True)[0]
        n_parts = valid_idx.shape[0]

        if n_parts == 0:
            Q_pos_per_batch.append(torch.tensor(0.0, device=pts.device))
            continue

        pts_b = pts[b]  # [N_sum, 3]
        pts_per_part_b = points_per_part[b, valid_idx]  # [n_parts]
        gt_t = gt_trans[offset[b] : offset[b + 1]]  # [n_parts, 3]
        gt_r = gt_rots[offset[b] : offset[b + 1]]  # [n_parts, 4]
        pred_t = pred_trans[offset[b] : offset[b + 1]]  # [n_parts, 3]
        pred_r = pred_rots[offset[b] : offset[b + 1]]  # [n_parts, 4]

        anchor_idx = pts_per_part_b.argmax()
        gt_anchor_rot = gt_r[anchor_idx]
        gt_anchor_trans = gt_t[anchor_idx]
        pred_anchor_rot = pred_r[anchor_idx]
        pred_anchor_trans = pred_t[anchor_idx]

        R_gt = p3dt.quaternion_to_matrix(gt_anchor_rot)
        R_pred = p3dt.quaternion_to_matrix(pred_anchor_rot)
        R_align = R_gt @ R_pred.transpose(-1, -2)
        T_align = gt_anchor_trans - (R_align @ pred_anchor_trans.unsqueeze(-1)).squeeze(
            -1
        )

        pts_all = []
        pred_all = []
        start = 0

        for i in range(n_parts):
            n = pts_per_part_b[i]
            p = pts_b[start : start + n]  # [n, 3]
            start += n

            pts_gt_i = (
                p3dt.quaternion_apply(gt_r[i].unsqueeze(0), p) + gt_t[i]
            )  # [n, 3]

            pts_pred_i = (
                p3dt.quaternion_apply(pred_r[i].unsqueeze(0), p) + pred_t[i]
            )  # [n, 3]
            pts_pred_i = (R_align @ pts_pred_i.transpose(0, 1)).transpose(
                0, 1
            ) + T_align

            pts_all.append(pts_gt_i)
            pred_all.append(pts_pred_i)

        intersection = []
        gt_sizes = []
        pred_sizes = []

        threshold = 0.01 

        for i in range(n_parts):
            gt_i = pts_all[i]
            pred_i = pred_all[i]

            dists, _, _ = knn_points(gt_i.unsqueeze(0), pred_i.unsqueeze(0), K=1)
            intersect = (dists[0].squeeze(-1) < threshold).float().sum()

            intersection.append(intersect)
            gt_sizes.append(gt_i.shape[0])
            pred_sizes.append(pred_i.shape[0])

        gt_sizes = torch.tensor(gt_sizes, dtype=torch.float32, device=pts.device)
        pred_sizes = torch.tensor(pred_sizes, dtype=torch.float32, device=pts.device)
        intersection = torch.stack(intersection)

        weights = gt_sizes / (gt_sizes.sum() + 1e-8)
        ratios = intersection / (pred_sizes + 1e-8)

        Q_pos = (weights * ratios).sum()
        Q_pos_per_batch.append(Q_pos)

    return torch.stack(Q_pos_per_batch)  # [B]


@torch.no_grad()
def calc_qpos(
    pts: torch.Tensor,  # [B, N_sum, 3]
    gt_trans: torch.Tensor,  # [valid_P, 3]
    gt_rots: torch.Tensor,  # [valid_P, 4]
    pred_trans: torch.Tensor,  # [valid_P, 3]
    pred_rots: torch.Tensor,  # [valid_P, 4]
    points_per_part: torch.Tensor,  # [B, P]
    part_valids: torch.Tensor,  # [B, P]
) -> torch.Tensor:
    B, P = part_valids.shape
    Q_pos_per_batch = []

    offset = torch.cat(
        [
            torch.zeros((1,), dtype=torch.long, device=pts.device),
            part_valids.sum(-1).cumsum(0),
        ]
    ) 

    for b in range(B):
        valid_idx = part_valids[b].nonzero(as_tuple=True)[0]
        n_parts = valid_idx.shape[0]

        if n_parts == 0:
            Q_pos_per_batch.append(torch.tensor(0.0, device=pts.device))
            continue

        pts_b = pts[b]  # [N_sum, 3]
        pts_per_part_b = points_per_part[b, valid_idx]  # [n_parts]
        gt_t = gt_trans[offset[b] : offset[b + 1]]  # [n_parts, 3]
        gt_r = gt_rots[offset[b] : offset[b + 1]]  # [n_parts, 4]
        pred_t = pred_trans[offset[b] : offset[b + 1]]  # [n_parts, 3]
        pred_r = pred_rots[offset[b] : offset[b + 1]]  # [n_parts, 4]

        pts_all = []
        pred_all = []
        start = 0

        for i in range(n_parts):
            n = pts_per_part_b[i]
            p = pts_b[start : start + n]  # [n, 3]
            start += n

            pts_gt_i = (
                p3dt.quaternion_apply(gt_r[i].unsqueeze(0), p) + gt_t[i]
            )  # [n, 3]

            pts_pred_i = (
                p3dt.quaternion_apply(pred_r[i].unsqueeze(0), p) + pred_t[i]
            )  # [n, 3]

            pts_all.append(pts_gt_i)
            pred_all.append(pts_pred_i)

        intersection = []
        gt_sizes = []
        pred_sizes = []

        threshold = 0.01  # distance threshold for point overlap

        for i in range(n_parts):
            gt_i = pts_all[i]
            pred_i = pred_all[i]

            dists, _, _ = knn_points(gt_i.unsqueeze(0), pred_i.unsqueeze(0), K=1)
            intersect = (dists[0].squeeze(-1) < threshold).float().sum()

            intersection.append(intersect)
            gt_sizes.append(gt_i.shape[0])
            pred_sizes.append(pred_i.shape[0])

        gt_sizes = torch.tensor(gt_sizes, dtype=torch.float32, device=pts.device)
        pred_sizes = torch.tensor(pred_sizes, dtype=torch.float32, device=pts.device)
        intersection = torch.stack(intersection)

        weights = gt_sizes / (gt_sizes.sum() + 1e-8)
        ratios = intersection / (pred_sizes + 1e-8)

        Q_pos = (weights * ratios).sum()
        Q_pos_per_batch.append(Q_pos)

    return torch.stack(Q_pos_per_batch)  # [B]
