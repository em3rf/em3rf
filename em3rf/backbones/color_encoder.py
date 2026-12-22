import torch
import torch.nn as nn


class ColorEncoder(nn.Module):
    def __init__(self, dim=32, nhead=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(3, dim)
        self.norm = nn.LayerNorm(dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dim = dim

    def forward(self, color_packed, offsets, device):
        start_idx = 0
        list_feats = []
        for end_idx in offsets:
            list_feats.append(color_packed[start_idx:end_idx])
            start_idx = end_idx

        padded_feats = torch.nn.utils.rnn.pad_sequence(list_feats, batch_first=True)
        x = self.input_proj(padded_feats)
        x = self.norm(x)  

        out = self.transformer(x) 

        packed_feats = []
        for i, end_idx in enumerate(offsets):
            actual_len = end_idx - (offsets[i - 1] if i > 0 else 0)
            packed_feats.append(out[i, :actual_len])

        return torch.cat(packed_feats, dim=0) 
