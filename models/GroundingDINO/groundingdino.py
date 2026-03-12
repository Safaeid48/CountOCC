import copy
from typing import List

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torchvision.ops import roi_align
from transformers import AutoTokenizer, BertModel, BertTokenizer, RobertaModel, RobertaTokenizerFast

from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor,
    accuracy,
    get_world_size,
    interpolate,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
)
from groundingdino.util.utils import get_phrases_from_posmap
from groundingdino.util.visualizer import COCOVisualizer
from groundingdino.util.vl_utils import create_positive_map_from_span

from ..registry import MODULE_BUILD_FUNCS
from .backbone import build_backbone
from .bertwarper import (
    BertModelWarper,
    generate_masks_with_special_tokens,
    generate_masks_with_special_tokens_and_transfer_map,
)
from .transformer import build_transformer
from .transformer_loca import TransformerEncoder
from .positional_encoding_loca import PositionalEncodingsFixed
from .utils import MLP, ContrastiveEmbed, sigmoid_focal_loss

from .matcher import build_matcher
import numpy as np


from .fim_decoder import FIMDecoder, FIMDecoderLayer
from .occlusion_gate import OcclusionGate
from .efficient_frm import EfficientFRM
from .moe_decoder import MoETransformerDecoder


class GroundingDINO(nn.Module):
    """This is the Cross-Attention Detector module that performs object detection"""

    def __init__(
        self,
        backbone,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        # two stage
        two_stage_type="no",  # ['no', 'standard']
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        num_patterns=0,
        dn_number=100,
        dn_box_noise_scale=0.4,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=100,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,
        # FOR FRM
        use_frm=True,
        inpainting_decoder_layers=2,
        # Mask-free gate + efficient FRM
        use_mask_free_gate=False,
        gate_hidden_dim=256,
        gate_selection_mode='topm',
        gate_threshold=0.5,
        gate_top_m=128,
        # Efficient FRM
        frm_window_size=8,
        frm_num_wsa_layers=1,
        frm_use_shifted_window=False,
        frm_num_points=4,
        # MoE decoder
        use_moe_decoder=False,
        moe_num_experts=3,
        moe_gate_hidden_dim=128,
    ):
        """Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = 256
        self.sub_sentence_present = sub_sentence_present

        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4

        # visual exemplar cropping
        self.feature_map_proj = nn.Conv2d(
            (256 + 512 + 1024), hidden_dim, kernel_size=1
        )
        self.feature_map_encoder = TransformerEncoder(
            3, hidden_dim, 8, 0.1, 1e-5,
            8, True, nn.GELU, True
        )
        self.feature_map_pos_embed = PositionalEncodingsFixed(hidden_dim)

        # for dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        # bert
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        self.bert = get_tokenlizer.get_pretrained_language_model(
            text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)
        self.bert = BertModelWarper(bert_model=self.bert)

        self.feat_map = nn.Linear(
            self.bert.config.hidden_size, self.hidden_dim, bias=True)
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)
        # freeze

        # special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(
            ["[CLS]", "[SEP]", ".", "?"])

        # prepare input projection layers
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim,
                                  kernel_size=3, stride=2, padding=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            assert two_stage_type == "no", "two_stage_type should be no if num_feature_levels=1 !!!"
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(
                            backbone.num_channels[-1], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )

        

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.box_pred_damping = box_pred_damping = None

        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # prepare pred layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        # prepare class & box embed
        _class_embed = ContrastiveEmbed()

        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(
                transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [_class_embed for i in range(
            transformer.num_decoder_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        # two stage
        self.two_stage_type = two_stage_type
        assert two_stage_type in ["no", "standard"], "unknown param {} of two_stage_type".format(
            two_stage_type
        )
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(
                    _bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(
                    _class_embed)

            self.refpoint_embed = None

        

        self.use_frm = use_frm

        if self.use_frm:
            
            self.backbone_channels = backbone.num_channels

           
            self.mask_tokens = nn.ParameterList([
                nn.Parameter(torch.randn(1, C) * 0.02)
                for C in self.backbone_channels
            ])

            
            self.fim_decoders = nn.ModuleList([
                self._build_fim_decoder(
                    C, nheads=8, num_layers=inpainting_decoder_layers)
                for C in self.backbone_channels
            ])

            self.text_projections = nn.ModuleList([
                nn.Linear(hidden_dim, C) if C != hidden_dim else nn.Identity()
                for C in self.backbone_channels
            ])

            self.pos_projections = nn.ModuleList([
                nn.Linear(self.hidden_dim,
                          C) if C != hidden_dim else nn.Identity()
                for C in self.backbone_channels
            ])

        # ── Mask-free Occlusion Gate ──────────────────────────────────
        self.use_mask_free_gate = use_mask_free_gate
        if self.use_mask_free_gate:
            self.occlusion_gate = OcclusionGate(
                feature_channels=backbone.num_channels,
                prompt_dim=hidden_dim,
                gate_hidden_dim=gate_hidden_dim,
                pos_dim=hidden_dim,
                selection_mode=gate_selection_mode,
                threshold=gate_threshold,
                top_m=gate_top_m,
            )
            # Efficient FRM (replaces oracle-mask FRM)
            self.efficient_frm = EfficientFRM(
                backbone_channels=backbone.num_channels,
                hidden_dim=hidden_dim,
                nhead=nheads,
                num_points=frm_num_points,
                window_size=frm_window_size,
                num_wsa_layers=frm_num_wsa_layers,
                use_shifted_window=frm_use_shifted_window,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
            )

        # ── MoE Decoder ──────────────────────────────────────────────
        self.use_moe_decoder = use_moe_decoder
        if self.use_moe_decoder:
            # Wrap the transformer decoder with MoE routing
            self.moe_decoder = MoETransformerDecoder(
                base_decoder=self.transformer.decoder,
                d_model=hidden_dim,
                d_ffn=transformer.decoder.layers[0].linear1.out_features
                    if hasattr(transformer.decoder.layers[0], 'linear1') else 2048,
                dropout=0.0,
                n_levels=num_feature_levels,
                n_heads=nheads,
                n_points=4,
                num_experts=moe_num_experts,
                gate_hidden_dim=moe_gate_hidden_dim,
                use_text_cross_attention=True,
            )

        self._reset_parameters()

    def _build_fim_decoder(self, d_model, nheads, num_layers):
        """Build a FIM decoder for a specific feature dimension"""
        # Ensure nheads divides d_model
        assert d_model % nheads == 0, f"d_model {d_model} must be divisible by nheads {nheads}"

        decoder_layer = FIMDecoderLayer(
            d_model=d_model,
            nhead=nheads,
            dim_feedforward=d_model * 4,  
            dropout=0.1,
            batch_first=True
        )
        return FIMDecoder(
            decoder_layer=decoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model)
        )

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    def add_exemplar_tokens(self, tokenized, text_dict, exemplar_tokens, labels):
        input_ids = tokenized["input_ids"]

        device = input_ids.device
        new_input_ids = []
        encoded_text = text_dict["encoded_text"]
        new_encoded_text = []
        text_token_mask = text_dict["text_token_mask"]
        new_text_token_mask = []
        position_ids = text_dict["position_ids"]
        text_self_attention_masks = text_dict["text_self_attention_masks"]

        for sample_ind in range(len(labels)):
            label = labels[sample_ind][0]
            exemplars = exemplar_tokens[sample_ind]
            label_count = -1
            assert len(input_ids[sample_ind]) == len(position_ids[sample_ind])
            for token_ind in range(len(input_ids[sample_ind])):
                input_id = input_ids[sample_ind][token_ind]


                if(
                    (token_ind<(len(input_ids[sample_ind])-1))
                    and (input_id == 1012 or input_id == 101)
                    and (input_ids[sample_ind][token_ind+1] == 1012)
                ):
                    ind_to_insert_exemplar = token_ind +1
                    break



                if (input_id not in self.specical_tokens) and (token_ind == 0 or (input_ids[sample_ind][token_ind - 1] in self.specical_tokens)):
                    label_count += 1
                if label_count == label:
                    # Get the index where to insert the exemplar tokens.
                    ind_to_insert_exemplar = token_ind
                    while input_ids[sample_ind][ind_to_insert_exemplar] not in self.specical_tokens:
                        ind_to_insert_exemplar += 1
                    break

            # * token indicates exemplar.
            new_input_ids.append(torch.cat([input_ids[sample_ind][:ind_to_insert_exemplar], torch.tensor(
                [1008] * exemplars.shape[0]).to(device), input_ids[sample_ind][ind_to_insert_exemplar:]]))
            new_encoded_text.append(torch.cat(
                [encoded_text[sample_ind][:ind_to_insert_exemplar, :], exemplars, encoded_text[sample_ind][ind_to_insert_exemplar:, :]]))
            new_text_token_mask.append(torch.full(
                (len(new_input_ids[sample_ind]),), True).to(device))

        tokenized['input_ids'] = torch.stack(new_input_ids)

        text_self_attention_masks, position_ids, _ = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, None)

        return {"encoded_text": torch.stack(new_encoded_text),
                "text_token_mask": torch.stack(new_text_token_mask),
                "position_ids": position_ids,
                "text_self_attention_masks": text_self_attention_masks}

    def combine_features(self, features):

        (bs, c, h, w) = (features[0].decompose()[0].shape[-4], features[0].decompose()[
            0].shape[-3], features[0].decompose()[0].shape[-2], features[0].decompose()[0].shape[-1])

        x = torch.cat([
            F.interpolate(feat.decompose()[0], size=(
                h, w), mode='bilinear', align_corners=True)
            for feat in features
        ], dim=1)

        x = self.feature_map_proj(x)

        # pos_emb = self.feature_map_pos_embed(bs, h, w, x.device)

        # pos_emb = pos_emb.flatten(2).permute(2, 0, 1)

        # x = x.flatten(2).permute(2, 0, 1)

        # x = self.feature_map_encoder(x, pos_emb, src_key_padding_mask=None, src_mask=None)

        # x = x.permute(1, 2, 0).reshape(-1, self.hidden_dim, h, w)

        return x

    

    def _compute_attention_from_outputs_logits(
        self,
        outputs_class,
        srcs_for_attention,
        samples_tensor,
        aggregate_method='weighted_sum',
        num_levels=4,
        allow_backprop=False
    ):
        """
        Compute gradient-based attention from already-computed outputs.
        This is called ONCE per forward pass, not multiple times.

        Args:
            outputs_class: Output predictions from transformer [num_layers, B, num_queries, num_classes] (logits)
            srcs_for_attention: List of feature maps with gradients enabled
            samples_tensor: Original input tensor for sizing
            aggregate_method: How to aggregate multi-level attention
            num_levels: max number of levels to use (in order)
            allow_backprop: if True, return CAM with grad (student); else detach (teacher)

        Returns:
            attention_map: [B, H, W] aggregated attention map
        """
        
        
        final_preds = outputs_class[-1]  # [B, num_queries, num_classes]
        B = final_preds.shape[0]
        target_size = samples_tensor.shape[-2:]

        # [B, Q] logits (max over classes/tokens)
        query_scores = final_preds.max(dim=-1).values
        # fixed top-k 
        k = min(900, query_scores.shape[1])
        
        matching_score = query_scores.topk(
            k, dim=1).values.mean(dim=1)  # [B]

        
        attention_maps = []
        level_strengths = []  

        
        level_weights = [1.0, 0.7, 0.5, 0.3]
        num_levels_to_process = min(num_levels, len(
            srcs_for_attention), len(level_weights))
        levels = tuple(srcs_for_attention[:num_levels_to_process])

        
        for i, src in enumerate(levels):
            if not src.requires_grad:
                
                print(
                    f"Warning: src[{i}] requires_grad=False; CAM may be zero if this is the student path")

        try:
            
            grads_tuple = torch.autograd.grad(
                outputs=matching_score.sum(),   
                inputs=levels,
                create_graph=False,             
                retain_graph=True,
                allow_unused=True
            )
        except RuntimeError as e:
            print(f"ERROR: autograd.grad failed for CAM computation: {e}")
            grads_tuple = (None,) * len(levels)

        
        for level_idx, (src_level, grads) in enumerate(zip(levels, grads_tuple)):
            if grads is None:
                print(f"Warning: Level {level_idx} gradients are None (skipping)")
                continue

            if not torch.isfinite(grads).all():
                print(
                    f"Warning: Level {level_idx} has NaN/Inf gradients (skipping)")
                continue

            
            weights = grads.mean(dim=(2, 3), keepdim=True)        # [B, C, 1, 1]
            attention_level = (weights * src_level).sum(dim=1)    # [B, h, w]
            attention_level = F.relu(attention_level)

            if attention_level.abs().sum() < 1e-6:
                print(
                    f"Warning: Level {level_idx} attention is all zeros (skipping)")
                continue

            
            if attention_level.shape[-2:] != target_size:
                attention_level = F.interpolate(
                    attention_level.unsqueeze(1),
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)

            attention_maps.append(attention_level)

            
            level_strengths.append(grads.abs().mean().detach())

        
        if len(attention_maps) == 0:
            print("ERROR: No valid attention maps computed!")
            print(f"Number of srcs: {len(srcs_for_attention)}")
            print(f"Matching score shape: {matching_score.shape}")
            print(f"Matching score requires_grad: {matching_score.requires_grad}")
            for i, src in enumerate(srcs_for_attention[:num_levels_to_process]):
                print(
                    f"src[{i}] requires_grad: {src.requires_grad}, shape: {getattr(src, 'shape', None)}")

            
            print("Using fallback: creating attention from first feature level (channel-average energy)")
            src_first = srcs_for_attention[0]
            attention_map = src_first.abs().mean(dim=1)  # [B, h, w]

            if attention_map.shape[-2:] != target_size:
                attention_map = F.interpolate(
                    attention_map.unsqueeze(1),
                    size=target_size,
                    mode='bilinear',
                    align_corners=False
                ).squeeze(1)
        else:
            if len(attention_maps) == 1:
                attention_map = attention_maps[0]
            else:
                if aggregate_method == 'max':
                    attention_map = torch.stack(
                        attention_maps, dim=0).max(dim=0)[0]
                else:
                    
                    try:
                        lw = torch.stack(level_strengths)  # [L]
                        
                        lw = (lw - lw.max()).exp()
                        lw = lw / (lw.sum() + 1e-6)
                        
                        stacked = torch.stack(
                            attention_maps, dim=0)  # [L, B, H, W]
                        attention_map = (stacked * lw.view(-1, 1, 1, 1)).sum(dim=0)
                    except Exception as e:
                        print(
                            f"Warning: data-driven level weighting failed ({e}); falling back to static weights")
                        total_weight = sum(level_weights[:len(attention_maps)])
                        attention_map = torch.stack(
                            [m * level_weights[i]
                                for i, m in enumerate(attention_maps)],
                            dim=0
                        ).sum(dim=0) / max(total_weight, 1e-6)

       
        H_final, W_final = attention_map.shape[1], attention_map.shape[2]
        attention_flat = attention_map.view(B, -1)  # [B, H*W]
        min_vals = attention_flat.min(dim=1, keepdim=True)[0]    # [B, 1]
        max_vals = attention_flat.max(dim=1, keepdim=True)[0]    # [B, 1]
        range_vals = max_vals - min_vals
        range_vals = torch.where(
            range_vals > 1e-8, range_vals, torch.ones_like(range_vals))
        attention_flat_norm = (attention_flat - min_vals) / range_vals
        attention_map_normalized = attention_flat_norm.view(B, H_final, W_final)

       
        return attention_map_normalized if allow_backprop else attention_map_normalized.detach()


    
    # feature extraction for reconstruction

    @torch.no_grad()
    def extract_all_levels_features(self, samples):
        """
        Return a list of backbone feature maps [ [B,C_l,H_l,W_l] for each level ] for a clean image.
        """
        was_training = self.training
        self.eval()
        feats, _ = self.backbone(samples)
        tensors = [f.decompose()[0] for f in feats]
        if was_training:
            self.train()
        return tensors

    @torch.jit.unused
    def _reconstruct_single_level(self, lvl, feature_nt, pos, occlusion_mask,
                              text_mem_raw, text_pad):
        """
        Inpaint features at a single pyramid level.
        
        Args:
            lvl: level index (0, 1, 2, 3)
            feature_nt: NestedTensor containing features and padding mask
            pos: positional encoding for this level [B, C, h, w]
            occlusion_mask: original occlusion mask [B, 1, H_orig, W_orig]
            text_mem_raw: raw text embeddings [B, L, 768]
            text_pad: text padding mask [B, L] (True = pad)
        
        Returns:
            NestedTensor with inpainted features
        """
        src, pad_mask = feature_nt.decompose()  # [B, C, h, w]
        B, C, h, w = src.shape

        
        if occlusion_mask.dim() == 3:
            occlusion_mask = occlusion_mask.unsqueeze(1)
        mask_dw = F.interpolate(
            occlusion_mask.float(),
            size=(h, w),
            mode="nearest"
        ).to(torch.bool)  # [B, 1, h, w]

        
        if not mask_dw.any():
            return feature_nt, mask_dw

        
        src_flat = src.flatten(2).transpose(1, 2)   # [B, HW, C]
        pos_flat = pos.flatten(2).transpose(1, 2)   # [B, HW, C]
        m_flat = mask_dw.flatten(1)                 # [B, HW]

        pos_proj = self.pos_projections[lvl](pos_flat)

        completed = src_flat.clone()

        
        text_mem = self.text_projections[lvl](text_mem_raw)  # [B, L, C]

        
        mask_token = self.mask_tokens[lvl]  # [1, C]
        decoder = self.fim_decoders[lvl]

        
        for b in range(B):
            m = m_flat[b]  # [HW]

            if not m.any():
                continue

            
            vis = src_flat[b][~m]   # [Nv, C]
            vpos = pos_proj[b][~m]  # [Nv, C]
            qpos = pos_proj[b][m]   # [Nq, C]

            Nv, Nq = vis.shape[0], qpos.shape[0]
            if Nv == 0 or Nq == 0:
                continue

            
            q = mask_token.expand(Nq, -1)  # [Nq, C]

            
            cond_mem = text_mem[b].unsqueeze(0)     # [1, L, C]
            cond_kpm = text_pad[b].unsqueeze(0)     # [1, L]

            
            out = decoder(
                tgt=q.unsqueeze(0),                  # [1, Nq, C]
                memory=vis.unsqueeze(0),             # [1, Nv, C]
                query_pos=qpos.unsqueeze(0),         # [1, Nq, C]
                pos=vpos.unsqueeze(0),               # [1, Nv, C]
                cond_memory=cond_mem,                # [1, L, C]
                cond_pos=None,
                cond_memory_key_padding_mask=cond_kpm  # [1, L]
            ).squeeze(0)  # [Nq, C]

            
            completed[b][m] = out

            # print("inpainted shape: ", out.shape, '\n')
            # print("inpainted feat: ", out, "\n")

        
        inpainted_src = completed.transpose(1, 2).view(B, C, h, w)

        
        return NestedTensor(inpainted_src, pad_mask), mask_dw

    

    def _forward_with_moe_decoder(self, srcs, masks, refpoint_embed, pos_embeds,
                                   tgt, attn_mask, text_dict, gate_values_pyr):
        """
        Run the transformer encoder, then use the MoE decoder instead of the base decoder.
        This mirrors Transformer.forward() but replaces the decoder call.
        """
        transformer = self.transformer

        # ─── Prepare encoder inputs (same as Transformer.forward) ───
        src_flatten = []
        mask_flatten = []
        lvl_pos_embed_flatten = []
        spatial_shapes = []
        for lvl, (src, mask, pos_embed) in enumerate(zip(srcs, masks, pos_embeds)):
            bs, c, h, w = src.shape
            spatial_shape = (h, w)
            spatial_shapes.append(spatial_shape)
            src = src.flatten(2).transpose(1, 2)
            mask = mask.flatten(1)
            pos_embed = pos_embed.flatten(2).transpose(1, 2)
            if transformer.num_feature_levels > 1 and transformer.level_embed is not None:
                lvl_pos_embed = pos_embed + transformer.level_embed[lvl].view(1, 1, -1)
            else:
                lvl_pos_embed = pos_embed
            lvl_pos_embed_flatten.append(lvl_pos_embed)
            src_flatten.append(src)
            mask_flatten.append(mask)

        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        lvl_pos_embed_flatten = torch.cat(lvl_pos_embed_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=src_flatten.device)
        level_start_index = torch.cat(
            (spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1])
        )
        valid_ratios = torch.stack([transformer.get_valid_ratio(m) for m in masks], 1)

        # ─── Run Encoder ───
        memory, memory_text = transformer.encoder(
            src_flatten,
            pos=lvl_pos_embed_flatten,
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            key_padding_mask=mask_flatten,
            memory_text=text_dict["encoded_text"],
            text_attention_mask=~text_dict["text_token_mask"],
            position_ids=text_dict["position_ids"],
            text_self_attention_masks=text_dict["text_self_attention_masks"],
        )
        text_dict["encoded_text"] = memory_text

        # ─── Prepare decoder queries (same as Transformer.forward) ───
        if transformer.two_stage_type == "standard":
            from .utils import gen_encoder_output_proposals
            output_memory, output_proposals = gen_encoder_output_proposals(
                memory, mask_flatten, spatial_shapes
            )
            output_memory = transformer.enc_output_norm(transformer.enc_output(output_memory))
            enc_outputs_class_unselected = transformer.enc_out_class_embed(output_memory, text_dict)
            topk_logits = enc_outputs_class_unselected.max(-1)[0]
            enc_outputs_coord_unselected = (
                transformer.enc_out_bbox_embed(output_memory) + output_proposals
            )
            topk = transformer.num_queries
            topk_proposals = torch.topk(topk_logits, topk, dim=1)[1]
            refpoint_embed_undetach = torch.gather(
                enc_outputs_coord_unselected, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            )
            refpoint_embed_ = refpoint_embed_undetach.detach()
            init_box_proposal = torch.gather(
                output_proposals, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4)
            ).sigmoid()
            tgt_undetach = torch.gather(
                output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, transformer.d_model)
            )
            if transformer.embed_init_tgt:
                tgt_ = transformer.tgt_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
            else:
                tgt_ = tgt_undetach.detach()

            if refpoint_embed is not None:
                refpoint_embed = torch.cat([refpoint_embed, refpoint_embed_], dim=1)
                tgt = torch.cat([tgt, tgt_], dim=1)
            else:
                refpoint_embed, tgt = refpoint_embed_, tgt_
        elif transformer.two_stage_type == "no":
            tgt_ = transformer.tgt_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
            refpoint_embed_ = transformer.refpoint_embed.weight[:, None, :].repeat(1, bs, 1).transpose(0, 1)
            if refpoint_embed is not None:
                refpoint_embed = torch.cat([refpoint_embed, refpoint_embed_], dim=1)
                tgt = torch.cat([tgt, tgt_], dim=1)
            else:
                refpoint_embed, tgt = refpoint_embed_, tgt_
            init_box_proposal = refpoint_embed_.sigmoid()

        # Compute per-image gate probability for routing signals.
        # FIX (v2): Use per-image [B] vector instead of batch-mean scalar so that
        # the router can differentiate occluded images from clean ones within the
        # same batch. With a batch-mean scalar every query in every image saw the
        # same gate signal → no routing diversity across batch → balance loss ≈ 0.
        per_image_gate_p = None
        if gate_values_pyr is not None:
            valid_levels = [g for g in gate_values_pyr if g is not None]
            if valid_levels:
                # g: [B, 1, H, W] → mean over H,W → [B]
                per_level_means = [g.mean(dim=(1, 2, 3)) for g in valid_levels]   # list of [B]
                per_image_gate_p = torch.stack(per_level_means, dim=0).mean(dim=0)  # [B]

        # ─── Run MoE Decoder ───
        result = self.moe_decoder(
            tgt=tgt.transpose(0, 1),
            memory=memory.transpose(0, 1),
            memory_key_padding_mask=mask_flatten,
            pos=lvl_pos_embed_flatten.transpose(0, 1),
            refpoints_unsigmoid=refpoint_embed.transpose(0, 1),
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=attn_mask,
            memory_text=text_dict["encoded_text"],
            text_attention_mask=~text_dict["text_token_mask"],
            gate_p=per_image_gate_p,
        )
        hs, references, all_routing_weights = result

        # ─── Postprocess ───
        if transformer.two_stage_type == "standard":
            hs_enc = tgt_undetach.unsqueeze(0)
            ref_enc = refpoint_embed_undetach.sigmoid().unsqueeze(0)
        else:
            hs_enc = ref_enc = None

        return hs, references, hs_enc, ref_enc, init_box_proposal, all_routing_weights

    def forward(self, samples: NestedTensor, exemplars: List, labels, targets: List = None, compute_attention=False, cam_stopgrad=False,**kw):
        """The forward expects a NestedTensor, which consists of:
           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1],
                           relative to the size of each individual image (disregarding possible padding).
                           See PostProcess for information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                            dictionnaries containing the two above keys for each decoder layer.
        """
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        # Extract image features from the backbone
        features, poss = self.backbone(samples)

        

        # text processing
        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]

        # encoder texts

        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(
            samples.device
        )

        one_hot_token = tokenized

        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, self.tokenizer
        )

        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:,
                                                            : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][:,
                                                                      : self.max_text_len]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][:,
                                                                      : self.max_text_len]

        # extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {
                k: v for k, v in tokenized.items() if k != "attention_mask"}
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            tokenized_for_encoder = tokenized

        bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.feat_map(
            bert_output["last_hidden_state"])  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }

        combined_features = self.combine_features(features)

        # Get visual exemplar tokens.
        bs = len(exemplars)
        num_exemplars = exemplars[0].shape[0]
        if num_exemplars > 0:
            exemplar_tokens = roi_align(combined_features, boxes=exemplars, output_size=(1, 1), spatial_scale=(
                1 / 8), aligned=True).squeeze(-1).squeeze(-1).reshape(bs, num_exemplars, -1)
        else:
            exemplar_tokens = None

        if exemplar_tokens is not None:
            text_dict = self.add_exemplar_tokens(
                tokenized, text_dict, exemplar_tokens, labels)

        occlusion_mask = kw.get("occlusion_mask", None)

        L = len(features)
        backbone_feats_original = [feat.decompose()[0].clone(
        ) for feat in features] if self.training else None

        # Project raw occluded backbone features → hidden_dim space BEFORE FRM.
        # backbone_feats_original is in backbone channel space (C_l ≠ hidden_dim for
        # deeper levels), while prompt_tokens (encoded_text) are in hidden_dim space.
        # Cosine similarity between them is meaningless unless projected.
        # input_proj[l]: Conv2d(C_backbone_l → hidden_dim) + GroupNorm — already
        # trained to map backbone features into the joint vision-language space.
        #
        # These are used by compute_prompt_alignment_loss (engine.py) to measure
        # the text-relevance drop at occluded positions, weighted by gate probs.
        if self.training and backbone_feats_original is not None:
            backbone_feats_proj_occ = [
                self.input_proj[l](backbone_feats_original[l])
                for l in range(len(backbone_feats_original))
            ]
        else:
            backbone_feats_proj_occ = None

        recon_feats_pyr = [None]*L
        occ_masks_pyr = [None]*L
        gate_values_pyr = None
        raw_recon_pyr_frm = None       # raw FRM output ẑ_i (before blending)
        selection_mask_pyr_frm = None  # binary selection mask per level

        # ── Mask-free gate + Efficient FRM (no oracle mask needed) ──
        if self.use_mask_free_gate:
            # Extract raw backbone features and positions
            raw_features = [feat.decompose()[0] for feat in features]

            # Prompt tokens = text + exemplar embeddings
            prompt_tokens = text_dict["encoded_text"]    # [B, L_text, hidden_dim]
            prompt_mask = text_dict["text_token_mask"]   # [B, L_text] True=valid

            # Run occlusion gate (mask-free)
            gate_values_pyr, selected_indices = self.occlusion_gate(
                features=raw_features,
                positions=[p for p in poss],
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )

            # Run efficient FRM
            # Returns (blended_features, raw_recon_pyr, selection_mask_pyr)
            #   blended_features   : NestedTensor list — fed into transformer
            #   raw_recon_pyr      : list of [B, M, C]  raw FRM output ẑ_i at
            #                        the M selected positions (requires_grad=True)
            #   selection_mask_pyr : list of [B, M]  flat indices of selected
            #                        tokens (used to gather teacher features in
            #                        engine.py for the direct reconstruction loss)
            features, raw_recon_pyr_frm, selection_mask_pyr_frm = self.efficient_frm(  # type: ignore[assignment]
                features=features,
                positions=poss,
                gate_values=gate_values_pyr,
                selected_indices=selected_indices,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )

            # Store for loss computation
            if self.training:
                for lvl in range(L):
                    if hasattr(features[lvl], 'decompose'):
                        recon_feats_pyr[lvl] = features[lvl].decompose()[0]
                    else:
                        recon_feats_pyr[lvl] = features[lvl]
                    h, w = recon_feats_pyr[lvl].shape[-2:]
                    occ_masks_pyr[lvl] = gate_values_pyr[lvl]  # [B, 1, h, w]

        # ── Legacy oracle-mask FRM (backward compat) ──
        elif self.use_frm and occlusion_mask is not None:
            text_mem_raw = text_dict["encoded_text"]
            text_keep = text_dict["text_token_mask"]
            text_pad = ~text_keep

            for lvl in range(L):
                inpainted_nt, _ = self._reconstruct_single_level(
                    lvl=lvl,
                    feature_nt=features[lvl],
                    pos=poss[lvl],
                    occlusion_mask=occlusion_mask,
                    text_mem_raw=text_mem_raw,
                    text_pad=text_pad
                )
                features[lvl] = inpainted_nt

            if self.training:
                for lvl in range(L):
                    recon_feats_pyr[lvl] = features[lvl].decompose()[0]
                    h, w = recon_feats_pyr[lvl].shape[-2:]
                    if occlusion_mask.dim() == 3:
                        mask_temp = occlusion_mask.unsqueeze(1)
                    else:
                        mask_temp = occlusion_mask
                    occ_masks_pyr[lvl] = F.interpolate(
                        mask_temp.float(), size=(h, w), mode='nearest'
                    )

        srcs, masks, poses = [], [], []
        num_backbone_lvls = len(features)

        srcs_for_attention = []
        
        for l in range(num_backbone_lvls):
            src_l, mask_l = features[l].decompose()  # [B, C_backbone_l, h, w]
            src_proj = self.input_proj[l](src_l)     # [B, hidden_dim, h, w]

            if compute_attention:
                srcs_for_attention.append(src_proj)

            srcs.append(src_proj)
            masks.append(mask_l)
            poses.append(poss[l])
            assert mask_l is not None

        
        for lvl in range(num_backbone_lvls, self.num_feature_levels):
            if lvl == num_backbone_lvls:
                
                src_in, mask_in = features[-1].decompose()
            else:
                
                src_in, mask_in = srcs[-1], masks[-1]

            
            src_extra = self.input_proj[lvl](src_in)

            if compute_attention and lvl < num_backbone_lvls + 2:  
                
                srcs_for_attention.append(src_extra)

            
            mask_extra = F.interpolate(
                mask_in.float().unsqueeze(1),
                size=src_extra.shape[-2:],
                mode="nearest"
            ).squeeze(1).to(torch.bool)

            
            pos_extra = self.backbone[1](NestedTensor(
                src_extra, mask_extra)).to(src_extra.dtype)

            srcs.append(src_extra)
            masks.append(mask_extra)
            poses.append(pos_extra)

        

        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        all_routing_weights = None

        if self.use_moe_decoder:
            # Use MoE decoder: run encoder first, then MoE decoder separately
            hs, reference, hs_enc, ref_enc, init_box_proposal, all_routing_weights = \
                self._forward_with_moe_decoder(
                    srcs, masks, input_query_bbox, poses,
                    input_query_label, attn_mask, text_dict, gate_values_pyr
                )
        else:
            hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
                srcs, masks, input_query_bbox, poses, input_query_label, attn_mask, text_dict
            )

       

        # deformable-detr-like anchor update
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + \
                inverse_sigmoid(layer_ref_sig)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)

        outputs_class = torch.stack(
            [
                layer_cls_embed(layer_hs, text_dict)
                for layer_cls_embed, layer_hs in zip(self.class_embed, hs)
            ]
        )

        out = {"pred_logits": outputs_class[-1],
               "pred_boxes": outputs_coord_list[-1]}

        
        attention_map = None
        if compute_attention:
            attention_map = self._compute_attention_from_outputs_logits(
                outputs_class=outputs_class,
                srcs_for_attention=srcs,
                samples_tensor=samples.tensors,
                allow_backprop=(not cam_stopgrad)

            )


        # Store FRM / gate outputs for loss computation
        if self.training and any(r is not None for r in recon_feats_pyr):
            out['recon_feats_pyr'] = recon_feats_pyr
            out['occ_masks_pyr'] = occ_masks_pyr
            # Raw occluded backbone features (BEFORE FRM reconstruction).
            # Used by compute_prompt_alignment_loss to measure the semantic
            # gap between occluded and clean features, weighted by gate probs.
            if backbone_feats_original is not None:
                out['backbone_feats_original'] = backbone_feats_original
            # input_proj-projected occluded features (hidden_dim space).
            # These share the same embedding space as prompt_tokens (encoded_text),
            # making cosine similarity between them semantically meaningful.
            if backbone_feats_proj_occ is not None:
                out['backbone_feats_proj_occ'] = backbone_feats_proj_occ
            # Raw FRM output ẑ_i (selected positions) — used by the DIRECT
            # reconstruction loss to give FRM a clean gradient not attenuated
            # by the blending factor p_i (fixes gradient-dilution bug).
            #   raw_recon_pyr      : list of [B, M, C]  (requires_grad=True)
            #   selection_mask_pyr : list of [B, M]  flat indices of selected tokens
            if raw_recon_pyr_frm is not None:
                out['raw_recon_pyr'] = raw_recon_pyr_frm
                out['selection_mask_pyr'] = selection_mask_pyr_frm  # now [B, M] indices

        if self.use_mask_free_gate and gate_values_pyr is not None:
            out['gate_values'] = gate_values_pyr

        # Store encoded text for prompt-alignment distillation loss
        if self.training:
            out['encoded_text'] = text_dict['encoded_text']
            out['text_token_mask'] = text_dict['text_token_mask']

        if all_routing_weights is not None and self.training:
            out['all_routing_weights'] = all_routing_weights

        # Used to calculate losses
        bs, len_td = text_dict['text_token_mask'].shape
        out['text_mask'] = torch.zeros(bs, self.max_text_len, dtype=torch.bool).to(
            samples.device
        )
        for b in range(bs):
            for j in range(len_td):
                if text_dict['text_token_mask'][b][j] == True:
                    out['text_mask'][b][j] = True

        # for intermediate outputs
        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(
                outputs_class, outputs_coord_list)
        out['token'] = one_hot_token
        # # for encoder output
        if hs_enc is not None:
            # prepare intermediate outputs
            interm_coord = ref_enc[-1]
            interm_class = self.transformer.enc_out_class_embed(
                hs_enc[-1], text_dict)
            out['interm_outputs'] = {
                'pred_logits': interm_class, 'pred_boxes': interm_coord}
            out['interm_outputs_for_matching_pre'] = {
                'pred_logits': interm_class, 'pred_boxes': init_box_proposal}

        # Always return a consistent (out, attention_map) tuple so callers can
        # safely unpack with `result, attn = model(...)` regardless of whether
        # compute_attention was True or False.  attention_map is None when not
        # requested (avoids "too many values to unpack" when unpacking a plain dict).
        return out, attention_map

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]


class SetCriterion(nn.Module):
    def __init__(self, matcher, weight_dict, focal_alpha, focal_gamma, losses):
        """ Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """ Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """

        pred_logits = outputs['pred_logits']
        device = pred_logits.device
        tgt_lengths = torch.as_tensor(
            [len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) !=
                     pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {'cardinality_error': card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i]
                                 for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(
            src_boxes[:, :2], target_boxes[:, :2], reduction='none')

        losses = {}
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(src_boxes),
            box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        # calculate the x,y and h,w loss
        with torch.no_grad():
            losses['loss_xy'] = loss_bbox[..., :2].sum() / num_boxes
            losses['loss_hw'] = loss_bbox[..., 2:].sum() / num_boxes

        return losses

    def token_sigmoid_binary_focal_loss(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs['pred_logits']
        new_targets = outputs['one_hot'].to(pred_logits.device)
        text_mask = outputs['text_mask']

        assert (new_targets.dim() == 3)
        assert (pred_logits.dim() == 3)  # batch x from x to

        bs, n, _ = pred_logits.shape
        alpha = self.focal_alpha
        gamma = self.focal_gamma
        if text_mask is not None:
            # ODVG: each sample has different mask
            text_mask = text_mask.repeat(1, pred_logits.size(1)).view(
                outputs['text_mask'].shape[0], -1, outputs['text_mask'].shape[1])
            pred_logits = torch.masked_select(pred_logits, text_mask)
            new_targets = torch.masked_select(new_targets, text_mask)

        new_targets = new_targets.float()
        p = torch.sigmoid(pred_logits)
        ce_loss = F.binary_cross_entropy_with_logits(
            pred_logits, new_targets, reduction="none")
        p_t = p * new_targets + (1 - p) * (1 - new_targets)
        loss = ce_loss * ((1 - p_t) ** gamma)

        if alpha >= 0:
            alpha_t = alpha * new_targets + (1 - alpha) * (1 - new_targets)
            loss = alpha_t * loss

        total_num_pos = 0
        for batch_indices in indices:
            total_num_pos += len(batch_indices[0])
        num_pos_avg_per_gpu = max(total_num_pos, 1.0)
        loss = loss.sum()/num_pos_avg_per_gpu

        losses = {'loss_ce': loss}
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i)
                              for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i)
                              for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.token_sigmoid_binary_focal_loss,
            'cardinality': self.loss_cardinality,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, cat_list, caption, return_indices=False):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
            
             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.
        """
        device = next(iter(outputs.values())).device
        one_hot = torch.zeros(outputs['pred_logits'].size(
        ), dtype=torch.int64)  # torch.Size([bs, 900, 256])
        token = outputs['token']

        label_map_list = []
        indices = []
        # Get the device from one_hot to ensure consistency
        target_device = one_hot.device

        for j in range(len(cat_list)):  # bs
            label_map = []
            for i in range(len(cat_list[j])):
                label_id = torch.tensor([i], device=target_device)
                # Pass input_ids and ensure returned tensor is on correct device
                per_label = create_positive_map_exemplar(
                    token['input_ids'][j], label_id, [101, 102, 1012, 1029])
                # Ensure tensor is on target device
                per_label = per_label.to(target_device)
                label_map.append(per_label)
            label_map = torch.stack(label_map, dim=0).squeeze(1)
            # Ensure stacked tensor is on target device
            label_map = label_map.to(target_device)

            label_map_list.append(label_map)
        for j in range(len(cat_list)):  # bs
            for_match = {
                "pred_logits": outputs['pred_logits'][j].unsqueeze(0),
                "pred_boxes": outputs['pred_boxes'][j].unsqueeze(0)
            }

            inds = self.matcher(for_match, [targets[j]], label_map_list[j])
            indices.extend(inds)
        # indices : A list of size batch_size, containing tuples of (index_i, index_j) where:
        # - index_i is the indices of the selected predictions (in order)
        # - index_j is the indices of the corresponding selected targets (in order)

        # import pdb; pdb.set_trace()
        tgt_ids = [v["labels"].cpu() for v in targets]
        # len(tgt_ids) == bs
        for i in range(len(indices)):
            tgt_ids[i] = tgt_ids[i][indices[i][1]]
            one_hot[i, indices[i][0]] = label_map_list[i][tgt_ids[i]].to(
                torch.long)
        outputs['one_hot'] = one_hot
        if return_indices:
            indices0_copy = indices
            indices_list = []

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes_list = [len(t["labels"]) for t in targets]
        num_boxes = sum(num_boxes_list)
        num_boxes = torch.as_tensor(
            [num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(
                loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for idx, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = []
                for j in range(len(cat_list)):  # bs
                    aux_output_single = {
                        'pred_logits': aux_outputs['pred_logits'][j].unsqueeze(0),
                        'pred_boxes': aux_outputs['pred_boxes'][j].unsqueeze(0)
                    }
                    inds = self.matcher(aux_output_single, [
                                        targets[j]], label_map_list[j])
                    indices.extend(inds)
                one_hot_aux = torch.zeros(
                    outputs['pred_logits'].size(), dtype=torch.int64)
                tgt_ids = [v["labels"].cpu() for v in targets]
                for i in range(len(indices)):
                    tgt_ids[i] = tgt_ids[i][indices[i][1]]
                    one_hot_aux[i, indices[i][0]
                                ] = label_map_list[i][tgt_ids[i]].to(torch.long)
                aux_outputs['one_hot'] = one_hot_aux
                aux_outputs['text_mask'] = outputs['text_mask']
                if return_indices:
                    indices_list.append(indices)
                for loss in self.losses:
                    kwargs = {}
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{idx}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # interm_outputs loss
        if 'interm_outputs' in outputs:
            interm_outputs = outputs['interm_outputs']
            indices = []
            for j in range(len(cat_list)):  # bs
                interm_output_single = {
                    'pred_logits': interm_outputs['pred_logits'][j].unsqueeze(0),
                    'pred_boxes': interm_outputs['pred_boxes'][j].unsqueeze(0)
                }
                inds = self.matcher(interm_output_single, [
                                    targets[j]], label_map_list[j])
                indices.extend(inds)
            one_hot_aux = torch.zeros(
                outputs['pred_logits'].size(), dtype=torch.int64)
            tgt_ids = [v["labels"].cpu() for v in targets]
            for i in range(len(indices)):
                tgt_ids[i] = tgt_ids[i][indices[i][1]]
                one_hot_aux[i, indices[i][0]
                            ] = label_map_list[i][tgt_ids[i]].to(torch.long)
            interm_outputs['one_hot'] = one_hot_aux
            interm_outputs['text_mask'] = outputs['text_mask']
            if return_indices:
                indices_list.append(indices)
            for loss in self.losses:
                kwargs = {}
                l_dict = self.get_loss(
                    loss, interm_outputs, targets, indices, num_boxes, **kwargs)
                l_dict = {k + f'_interm': v for k, v in l_dict.items()}
                losses.update(l_dict)

        if return_indices:
            indices_list.append(indices0_copy)
            return losses, indices_list

        return losses


class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""

    def __init__(self, num_select=100, text_encoder_type='text_encoder_type', nms_iou_threshold=-1, use_coco_eval=False, args=None) -> None:
        super().__init__()
        self.num_select = num_select
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        if args.use_coco_eval:
            from pycocotools.coco import COCO
            coco = COCO(args.coco_val_path)
            category_dict = coco.loadCats(coco.getCatIds())
            cat_list = [item['name'] for item in category_dict]
        else:
            cat_list = args.label_list
        caption = " . ".join(cat_list) + ' .'
        tokenized = self.tokenizer(
            caption, padding="longest", return_tensors="pt")
        label_list = torch.arange(len(cat_list))
        pos_map = create_positive_map(tokenized, label_list, cat_list, caption)
        # build a mapping from label_id to pos_map
        if args.use_coco_eval:
            id_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28, 26: 31, 27: 32, 28: 33, 29: 34, 30: 35, 31: 36, 32: 37, 33: 38, 34: 39, 35: 40, 36: 41, 37: 42, 38: 43, 39: 44, 40: 46,
                      41: 47, 42: 48, 43: 49, 44: 50, 45: 51, 46: 52, 47: 53, 48: 54, 49: 55, 50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61, 56: 62, 57: 63, 58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74, 65: 75, 66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84, 74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90}
            new_pos_map = torch.zeros((91, 256))
            for k, v in id_map.items():
                new_pos_map[v] = pos_map[k]
            pos_map = new_pos_map

        self.nms_iou_threshold = nms_iou_threshold
        self.positive_map = pos_map

    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        prob_to_token = out_logits.sigmoid()
        pos_maps = self.positive_map.to(prob_to_token.device)
        for label_ind in range(len(pos_maps)):
            if pos_maps[label_ind].sum() != 0:
                pos_maps[label_ind] = pos_maps[label_ind] / \
                    pos_maps[label_ind].sum()

        prob_to_label = prob_to_token @ pos_maps.T

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = prob_to_label
        topk_values, topk_indexes = torch.topk(
            prob.view(prob.shape[0], -1), num_select, dim=1)
        scores = topk_values
        topk_boxes = torch.div(
            topk_indexes, prob.shape[2], rounding_mode='trunc')
        labels = topk_indexes % prob.shape[2]
        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        # if test:
        #     assert not not_to_xyxy
        #     boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]
        boxes = torch.gather(
            boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold)
                            for b, s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i]}
                       for s, l, b, i in zip(scores, labels, boxes, item_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b}
                       for s, l, b in zip(scores, labels, boxes)]
        results = [{'scores': s, 'labels': l, 'boxes': b}
                   for s, l, b in zip(scores, labels, boxes)]
        return results


@MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdino")
def build_groundingdino(args):
    device = torch.device(args.device)
    backbone = build_backbone(args)
    transformer = build_transformer(args)

    dn_labelbook_size = args.dn_labelbook_size
    dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
    sub_sentence_present = args.sub_sentence_present

    model = GroundingDINO(
        backbone,
        transformer,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        iter_update=True,
        query_dim=4,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
        two_stage_type=args.two_stage_type,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        num_patterns=args.num_patterns,
        dn_number=0,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=dn_labelbook_size,
        text_encoder_type=args.text_encoder_type,
        sub_sentence_present=sub_sentence_present,
        max_text_len=args.max_text_len,
        #args for frm
        use_frm=getattr(args, 'use_frm', True),
        inpainting_decoder_layers=getattr(
            args, 'inpainting_decoder_layers', 2),
        # Mask-free gate + efficient FRM
        use_mask_free_gate=getattr(args, 'use_mask_free_gate', False),
        gate_hidden_dim=getattr(args, 'gate_hidden_dim', 256),
        gate_selection_mode=getattr(args, 'gate_selection_mode', 'topm'),
        gate_threshold=getattr(args, 'gate_threshold', 0.5),
        gate_top_m=getattr(args, 'gate_top_m', 128),
        frm_window_size=getattr(args, 'frm_window_size', 8),
        frm_num_wsa_layers=getattr(args, 'frm_num_wsa_layers', 1),
        frm_use_shifted_window=getattr(args, 'frm_use_shifted_window', False),
        frm_num_points=getattr(args, 'frm_num_points', 4),
        # MoE decoder
        use_moe_decoder=getattr(args, 'use_moe_decoder', False),
        moe_num_experts=getattr(args, 'moe_num_experts', 3),
        moe_gate_hidden_dim=getattr(args, 'moe_gate_hidden_dim', 128),
    )

    matcher = build_matcher(args)

    # prepare weight dict
    weight_dict = {'loss_ce': args.cls_loss_coef,
                   'loss_bbox': args.bbox_loss_coef}
    weight_dict['loss_giou'] = args.giou_loss_coef
    clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

    clean_weight_dict = copy.deepcopy(weight_dict)

    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update(
                {k + f'_{i}': v for k, v in clean_weight_dict.items()})
        weight_dict.update(aux_weight_dict)

    if args.two_stage_type != 'no':
        interm_weight_dict = {}
        try:
            no_interm_box_loss = args.no_interm_box_loss
        except:
            no_interm_box_loss = False
        _coeff_weight_dict = {
            'loss_ce': 1.0,
            'loss_bbox': 1.0 if not no_interm_box_loss else 0.0,
            'loss_giou': 1.0 if not no_interm_box_loss else 0.0,
        }
        try:
            interm_loss_coef = args.interm_loss_coef
        except:
            interm_loss_coef = 1.0
        interm_weight_dict.update({k + f'_interm': v * interm_loss_coef *
                                  _coeff_weight_dict[k] for k, v in clean_weight_dict_wo_dn.items()})
        weight_dict.update(interm_weight_dict)

    # losses = ['labels', 'boxes', 'cardinality']
    losses = ['labels', 'boxes']

    criterion = SetCriterion(matcher=matcher, weight_dict=weight_dict,
                             focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma, losses=losses
                             )
    criterion.to(device)
    postprocessors = {'bbox': PostProcess(
        num_select=args.num_select, text_encoder_type=args.text_encoder_type, nms_iou_threshold=args.nms_iou_threshold, args=args)}

    return model, criterion, postprocessors


def create_positive_map(tokenized, tokens_positive, cat_list, caption):
    """construct a map such that positive_map[i,j] = True iff box i is associated to token j"""
    positive_map = torch.zeros((len(tokens_positive), 256), dtype=torch.float)

    for j, label in enumerate(tokens_positive):

        start_ind = caption.find(cat_list[label])
        end_ind = start_ind + len(cat_list[label]) - 1
        beg_pos = tokenized.char_to_token(start_ind)
        try:
            end_pos = tokenized.char_to_token(end_ind)
        except:
            end_pos = None
        if end_pos is None:
            try:
                end_pos = tokenized.char_to_token(end_ind - 1)
                if end_pos is None:
                    end_pos = tokenized.char_to_token(end_ind - 2)
            except:
                end_pos = None
        # except Exception as e:
        #     print("beg:", beg, "end:", end)
        #     print("token_positive:", tokens_positive)
        #     # print("beg_pos:", beg_pos, "end_pos:", end_pos)
        #     raise e
        # if beg_pos is None:
        #     try:
        #         beg_pos = tokenized.char_to_token(beg + 1)
        #         if beg_pos is None:
        #             beg_pos = tokenized.char_to_token(beg + 2)
        #     except:
        #         beg_pos = None
        # if end_pos is None:
        #     try:
        #         end_pos = tokenized.char_to_token(end - 2)
        #         if end_pos is None:
        #             end_pos = tokenized.char_to_token(end - 3)
        #     except:
        #         end_pos = None
        if beg_pos is None or end_pos is None:
            continue
        if beg_pos < 0 or end_pos < 0:
            continue
        if beg_pos > end_pos:
            continue
        # assert beg_pos is not None and end_pos is not None
        positive_map[j, beg_pos: end_pos + 1].fill_(1)
    return positive_map


def create_positive_map_exemplar(input_ids, label, special_tokens):
    """
    Optimized version to avoid CUDA timeout by using vectorized operations.
    This eliminates element-wise tensor operations in Python loops that cause
    millions of GPU-CPU memory transfers.
    """
    # Store the ORIGINAL device BEFORE converting to CPU (CRITICAL FIX)
    original_device = input_ids.device

    # Convert to CPU for indexing operations (avoid CUDA-CPU transfers)
    input_ids_cpu = input_ids.cpu().detach() if input_ids.is_cuda else input_ids.detach()
    special_tokens_set = set(special_tokens)

    # Find all token indices that are NOT special tokens
    non_special_mask = [iid.item() not in special_tokens_set for iid in input_ids_cpu]
    token_positions = [i for i, is_non_special in enumerate(non_special_mask) if is_non_special]

    # Count label boundaries (tokens preceded by special tokens or at position 0)
    label_boundaries = []
    for pos in token_positions:
        if pos == 0 or (pos > 0 and input_ids_cpu[pos - 1].item() in special_tokens_set):
            label_boundaries.append(pos)

    # Find the start position for the requested label
    if label >= len(label_boundaries):
        # Label index out of range, return zeros on ORIGINAL device
        tokens_positive = torch.zeros(256, dtype=torch.float, device=original_device)
        return tokens_positive

    start_pos = label_boundaries[label]

    # Find end position (next special token after start)
    end_pos = start_pos
    while end_pos < len(input_ids_cpu) and input_ids_cpu[end_pos].item() not in special_tokens_set:
        end_pos += 1

    # Create the positive map on the ORIGINAL device (not CPU)
    tokens_positive = torch.zeros(256, dtype=torch.float, device=original_device)
    if end_pos <= 256:
        tokens_positive[start_pos:end_pos] = 1.0

    return tokens_positive
