# --- add imports / keep existing ---
import copy
import torch
from torch import nn

class FIMDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def forward(self, tgt, memory,
                tgt_mask=None,
                memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None,
                pos=None,
                query_pos=None,
                # NEW: prompt conditioning
                cond_memory=None,
                cond_pos=None,
                cond_memory_key_padding_mask=None):
        output = tgt
        for layer in self.layers:
            output = layer(
                output, memory,
                tgt_mask=tgt_mask,
                memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                pos=pos,
                query_pos=query_pos,
                cond_memory=cond_memory,
                cond_pos=cond_pos,
                cond_memory_key_padding_mask=cond_memory_key_padding_mask,
            )
        if self.norm is not None:
            output = self.norm(output)
        return output


class FIMDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=1024, dropout=0.1,
                 activation="relu", normalize_before=False, batch_first=True):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)  # image memory
        # NEW: prompt-conditioning attention
        self.cond_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first)       # prompt memory

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_cond = nn.LayerNorm(d_model)   # NEW
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout_cond = nn.Dropout(dropout)  # NEW
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.ReLU(inplace=True) if activation == "relu" else nn.GELU()
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward(self, tgt, memory,
                tgt_mask=None,
                memory_mask=None,
                tgt_key_padding_mask=None,
                memory_key_padding_mask=None,
                pos=None,
                query_pos=None,
                # NEW: prompt-conditioning inputs
                cond_memory=None,
                cond_pos=None,
                cond_memory_key_padding_mask=None):
        # 1) self-attn over queries
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # 2) cross-attn to visible image tokens
        tgt2 = self.multihead_attn(
            query=self.with_pos_embed(tgt, query_pos),
            key=self.with_pos_embed(memory, pos),
            value=memory,
            attn_mask=memory_mask,
            key_padding_mask=memory_key_padding_mask
        )[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # 3) NEW: cross-attn to prompt tokens (text + exemplars)
        if cond_memory is not None:
            tgt2 = self.cond_attn(
                query=self.with_pos_embed(tgt, query_pos),
                key=self.with_pos_embed(cond_memory, cond_pos),
                value=cond_memory,
                key_padding_mask=cond_memory_key_padding_mask
            )[0]
            tgt = self.norm_cond(tgt + self.dropout_cond(tgt2))

        # 4) FFN
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(tgt2))
        return tgt
