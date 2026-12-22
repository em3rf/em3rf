import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoOverlapLoss(nn.Module):
    def __init__(self, grid_size=32, grid_bound=1.0, blur_sigma=1.0, eps=1e-6):
        super().__init__()

        self.G = grid_size
        self.bound = grid_bound
        self.eps = eps
        k = int(2 * math.ceil(3 * blur_sigma) + 1)

        coords = torch.arange(k, dtype=torch.float32) - (k - 1) / 2
        gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")

        kernel = torch.exp(-(gx**2 + gy**2 + gz**2) / (2 * blur_sigma**2))
        kernel = kernel / kernel.sum()

        self.register_buffer("kernel", kernel.view(1, 1, k, k, k), persistent=False)

    def forward(self, transformed_points, point_to_part_idx, valid_P, batch_indices):
        device = transformed_points.device
        dtype = transformed_points.dtype

        point_to_part_idx = point_to_part_idx.long()

        coords = (transformed_points + self.bound) / (2 * self.bound) * (self.G - 1)
        coords = torch.clamp(coords, 0.001, self.G - 1.001)

        coords_fl = coords.floor()
        frac = coords - coords_fl

        x0, y0, z0 = (
            coords_fl[:, 0].long(),
            coords_fl[:, 1].long(),
            coords_fl[:, 2].long(),
        )
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
        dx, dy, dz = frac[:, 0], frac[:, 1], frac[:, 2]

        w = [
            (1 - dx) * (1 - dy) * (1 - dz),
            dx * (1 - dy) * (1 - dz),
            (1 - dx) * dy * (1 - dz),
            dx * dy * (1 - dz),
            (1 - dx) * (1 - dy) * dz,
            dx * (1 - dy) * dz,
            (1 - dx) * dy * dz,
            dx * dy * dz,
        ]

        base = point_to_part_idx * (self.G**3)

        def idx(ix, iy, iz):
            return base + ix * (self.G**2) + iy * self.G + iz

        flat = torch.zeros(valid_P * self.G**3, device=device, dtype=dtype)

        corners = [
            (x0, y0, z0),
            (x1, y0, z0),
            (x0, y1, z0),
            (x1, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x0, y1, z1),
            (x1, y1, z1),
        ]

        for weight, (ix, iy, iz) in zip(w, corners):
            flat.scatter_add_(0, idx(ix, iy, iz), weight)

        grid = flat.view(valid_P, 1, self.G, self.G, self.G)

        k = self.kernel.shape[-1]
        M = F.conv3d(grid, self.kernel, padding=k // 2).squeeze(1)

        M = M / (M.view(valid_P, -1).max(dim=1)[0].view(valid_P, 1, 1, 1) + self.eps)

        total = torch.zeros((), device=device)
        count = 0

        for b in torch.unique(batch_indices):
            mask = batch_indices == b
            Mb = M[mask]

            if Mb.shape[0] < 2:
                continue

            A = Mb.unsqueeze(1)
            B = Mb.unsqueeze(0)

            inter = torch.minimum(A, B).sum((2, 3, 4))
            union = torch.maximum(A, B).sum((2, 3, 4)) + self.eps

            iou = inter / union
            n = iou.shape[0]
            total += (iou.sum() - torch.diagonal(iou).sum()) / 2
            count += n * (n - 1) / 2

        if count == 0:
            return transformed_points.sum() * 0

        return total / count
