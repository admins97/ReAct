import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from easydict import EasyDict as edict
from Models.ReAct.model_components import *

from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt


class Base(nn.Module):
    def __init__(self, config):
        super(Base, self).__init__()
        self.config = config
        self.reset_parameters()

    def reset_parameters(self):
        """ Initialize the weights."""

        def re_init(module):
            if isinstance(module, (nn.Linear, nn.Embedding)):
                # Slightly different from the TF version which uses truncated_normal for initialization
                # cf https://github.com/pytorch/pytorch/pull/5617
                module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            elif isinstance(module, nn.LayerNorm):
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
            elif isinstance(module, nn.Conv1d):
                module.reset_parameters()
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()

        self.apply(re_init)

    def forward(self, batch):
        raise NotImplementedError
    
    def encode_query(self, query_feat, query_mask):
        query_count = query_mask.sum(dim=1)  # (Nq)
        encoded_query = []
        for i in range(query_feat.size(0)):
            encoded_query.append(query_feat[i, int(query_count[i] - 1), :])

        video_query = torch.stack(encoded_query, dim=0)

        return video_query

    def get_sim_scores(self, query, feat):
        scores = torch.matmul(feat, query.t())
        scores = scores.permute(2, 1, 0)
        scores, _ = torch.max(scores, dim=1)
        
        return scores

    def get_pred(self, query, feat=None, return_unnorm=False):
        
        # get clip-level retrieval scores
        scores = self.get_sim_scores(
            F.normalize(query, dim=-1), F.normalize(feat, dim=-1))
        
        if return_unnorm:
            scores_unnorm = self.get_sim_scores(query, feat)
            
            return scores, scores_unnorm
        else:
            return scores
    
    def get_label_dict(self, query_labels):
        label_dict = {}
        for index, label in enumerate(query_labels):
            if label in label_dict:
                label_dict[label].append(index)
            else:
                label_dict[label] = []
                label_dict[label].append(index)
        
        return label_dict
    

class ZS_Image(Base):
    def __init__(self, config):
        super(ZS_Image, self).__init__(config)


class CMAD_v1(Base):
    def __init__(self, config):
        super(CMAD_v1, self).__init__(config)
        
        self.ratio = config['ratio']
        self.use_ML = config['use_ML']
        self.multi_ratio = config['multi_ratio']
        if config['clip_type'] == 'b32':
            self.dim = 512
        elif config['clip_type'] == 'l14':
            self.dim = 768
        
        encoder_dict = edict(
            query_dim = self.dim,
            key_dim = self.dim,
            value_dim = self.dim,
            hidden_dim = self.dim,
            num_attn_heads = config.n_heads,
            attn_dropout=config.drop,
            dropout=config.drop
            )
        self.encoder = nn.ModuleList([
            FeatCrossAttention_Video(encoder_dict),
        ])
        self.proj_video = LinearLayer(
            2304, self.dim, layer_norm=True, dropout=config.input_drop, relu=True)        

    def get_kld_loss(self, teacher_relation, student_relation, tau=0.01):
        teacher_relation = F.softmax(teacher_relation.detach() / tau, dim=-1)
        student_relation = F.log_softmax(student_relation / tau, dim=-1)
        
        loss_kld = F.kl_div(student_relation, teacher_relation, reduction="batchmean")
        
        return loss_kld

    def get_pre_relation(self, feat_image, feat_video, query_feat, attn_weight, ratio):
        # reshape for relation
        feat_image = feat_image.view(*feat_image.size()[:-1], self.config.n_heads, -1)
        feat_image = feat_image.permute(0, 2, 1, 3)
        
        batch, head, frame, dimension = feat_image.shape
        feat_image = feat_image.reshape(batch, head, frame // ratio, ratio, dimension)
        feat_image = torch.matmul(attn_weight, feat_image)
        feat_image = feat_image.reshape(batch, head, frame // ratio, dimension)
        feat_image = feat_image.permute(0, 2, 1, 3).contiguous()
        feat_image = feat_image.view(*feat_image.shape[:-2], -1)
        
        feat_image = feat_image.reshape(-1, self.dim)
        feat_video = feat_video.reshape(-1, 2304)
        
        sim_bw_img_qry = F.normalize(feat_image, dim=-1) @ F.normalize(query_feat, dim=-1).t()
        sim_bw_video = F.normalize(feat_video, dim=-1) @ F.normalize(feat_video, dim=-1).t()
        
        return sim_bw_img_qry, sim_bw_video

    def get_post_relation(self, feat_mix, query_feat):
        feat_mix = feat_mix.reshape(-1, self.dim)
        
        sim_bw_mix_qry = F.normalize(feat_mix, dim=-1) @ F.normalize(query_feat, dim=-1).t()
        sim_bw_mix = F.normalize(feat_mix, dim=-1) @ F.normalize(feat_mix, dim=-1).t()

        return sim_bw_mix_qry, sim_bw_mix

    def align_video(self, feat_image, feat_video, return_loss=False, query_end=None):
        if self.use_ML:
            feat_mix_list = []
            kld_qry_list = []
            kld_video_list = []
            for ratio, feat_video_ratio in zip(self.multi_ratio, feat_video):
                feat_mix_ratio = self.proj_video(feat_video_ratio)
                for encoder in self.encoder:
                    feat_mix_ratio, attn_weight_ratio = encoder(feat_mix_ratio, feat_image, ratio)
                feat_mix_list.append(feat_mix_ratio)
                
                if return_loss:
                    # get pre- & post- relations
                    sim_bw_img_qry_ratio, sim_bw_video_ratio = self.get_pre_relation(
                        feat_image, feat_video_ratio, query_end, attn_weight_ratio, ratio)
                    sim_bw_mix_qry_ratio, sim_bw_mix_ratio = self.get_post_relation(feat_mix_ratio, query_end)
                    # compute kld & mse loss
                    kld_qry_ratio = self.get_kld_loss(teacher_relation=sim_bw_img_qry_ratio, 
                                                    student_relation=sim_bw_mix_qry_ratio)
                    kld_video_ratio = self.get_kld_loss(teacher_relation=sim_bw_video_ratio, 
                                                        student_relation=sim_bw_mix_ratio)
                    # append loss
                    kld_qry_list.append(kld_qry_ratio)
                    kld_video_list.append(kld_video_ratio)
                    
            if return_loss:
                return feat_mix_list, kld_qry_list, kld_video_list
            else:        
                return feat_mix_list
            
        else:
            feat_mix = self.proj_video(feat_video)
            for encoder in self.encoder:
                feat_mix, attn_weight = encoder(feat_mix, feat_image, self.ratio)
            
            if return_loss:
                # get pre- & post- relations
                sim_bw_img_qry, sim_bw_video = self.get_pre_relation(
                    feat_image, feat_video, query_end, attn_weight, self.ratio)
                sim_bw_mix_qry, sim_bw_mix = self.get_post_relation(feat_mix, query_end)
                
                # compute kld & mse loss
                kld_qry = self.get_kld_loss(teacher_relation=sim_bw_img_qry, 
                                            student_relation=sim_bw_mix_qry)
                kld_video = self.get_kld_loss(teacher_relation=sim_bw_video, 
                                            student_relation=sim_bw_mix)
                
                return feat_mix, kld_qry, kld_video
        
            else:
                return feat_mix
    
    def forward(self, batch):
        # w/o mean-pooling features
        feat_image = batch['frame_video_features_image']
        feat_video = batch['frame_video_features_video']
        
        # text features
        query_feat = batch['text_feat']
        query_mask = batch['text_mask']
        query_end = self.encode_query(query_feat, query_mask)
        
        # (query-to-single-video)
        query_labels = batch['text_labels']
        # (video-to-multiple-query)
        label_dict = self.get_label_dict(query_labels)
        
        feat_mix, kld_qry, kld_video = self.align_video(
            feat_image, feat_video, return_loss=True, query_end=query_end)
        
        if self.use_ML:
            feat_mix = torch.cat(feat_mix, dim=1)
            kld_qry = torch.stack(kld_qry, dim=0).mean()
            kld_video = torch.stack(kld_video, dim=0).mean()
        scores, scores_unnorm = self.get_pred(query_end, feat_mix, return_unnorm=True)
        kld_list = [kld_qry, kld_video]
        
        return [scores,
                scores_unnorm,
                label_dict,
                kld_list]


class CMAD_v2(CMAD_v1):
    def __init__(self, config):
        super(CMAD_v2, self).__init__(config)
        
        self.ratio = config['ratio']
        if config['clip_type'] == 'b32':
            self.dim = 512
        elif config['clip_type'] == 'l14':
            self.dim = 768
        
        encoder_dict = edict(
            query_dim = self.dim,
            key_dim = self.dim,
            value_dim = self.dim,
            hidden_dim = self.dim,
            num_attn_heads = config.n_heads,
            attn_dropout=config.drop,
            dropout=config.drop,
            ratio=self.ratio
            )
        self.encoder = nn.ModuleList([
            FeatCrossAttention_Video(encoder_dict),
            FeatCrossAttention_Video(encoder_dict)
        ])
        self.proj_video = LinearLayer(
            2304, self.dim, layer_norm=True, dropout=config.input_drop, relu=True)        


class GDB_v1(CMAD_v1):
    def __init__(self, config):
        super(GDB_v1, self).__init__(config)    
        
        self.frame_len = 128
        self.weight_token_image = nn.Parameter(torch.randn(1, 1, config.hidden_size))

        self.image_proj = LinearLayer(
            config.visual_input_size, config.hidden_size, layer_norm=True, dropout=config.input_drop, relu=True)
        self.image_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=config.max_ctx_l, hidden_size=config.hidden_size, dropout=config.input_drop)
        self.image_encoder = DyGMMBlock(
            edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size, 
                  hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads, 
                  attention_probs_dropout_prob=config.drop, frame_len=self.frame_len, 
                  sft_factor=config.sft_factor,
                  use_ML=False,
                  multi_ratio=False))
        
        self.query_image_proj = LinearLayer(
            config.query_input_size, config.hidden_size, layer_norm=True, dropout=config.input_drop, relu=True)
        self.query_image_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=config.max_desc_l, hidden_size=config.hidden_size, dropout=config.input_drop)
        self.query_image_encoder = BertAttention(
            edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size, 
                  hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads, 
                  attention_probs_dropout_prob=config.drop))
        self.query_image_vector_mapping = nn.Linear(config.hidden_size, out_features=1, bias=False)
        
        
        self.weight_token_video = nn.Parameter(torch.randn(1, 1, config.hidden_size))
        self.video_proj = LinearLayer(
            config.visual_input_size, config.hidden_size, layer_norm=True, dropout=config.input_drop, relu=True)
        self.video_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=config.max_ctx_l, hidden_size=config.hidden_size, dropout=config.input_drop)
        
        if self.use_ML:
            ml_frame_len = 0
            for ratio in self.multi_ratio:
                ml_frame_len += self.frame_len // ratio
        else:
            ml_frame_len = self.frame_len // self.ratio
        self.video_encoder = DyGMMBlock(
            edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size, 
                    hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads, 
                    attention_probs_dropout_prob=config.drop, frame_len=ml_frame_len, 
                    sft_factor=config.sft_factor,
                    use_ML=self.use_ML, 
                    multi_ratio=self.multi_ratio))
        
        self.query_video_proj = LinearLayer(
            config.query_input_size, config.hidden_size, layer_norm=True, dropout=config.input_drop, relu=True)
        self.query_video_pos_embed = TrainablePositionalEncoding(
            max_position_embeddings=config.max_desc_l, hidden_size=config.hidden_size, dropout=config.input_drop)
        self.query_video_encoder = BertAttention(
            edict(hidden_size=config.hidden_size, intermediate_size=config.hidden_size, 
                hidden_dropout_prob=config.drop, num_attention_heads=config.n_heads, 
                attention_probs_dropout_prob=config.drop))
        self.query_video_vector_mapping = nn.Linear(config.hidden_size, out_features=1, bias=False)
        
        self.create_ratio_mask()
        self.reset_parameters()
        
    def create_ratio_mask(self):
        mask_sa_list = [torch.ones(self.frame_len // ratio, 
                                   self.frame_len // ratio) for ratio in self.multi_ratio]        
        mask_sa = torch.block_diag(*mask_sa_list)
        mask_sa = mask_sa.unsqueeze(dim=0)
        self.register_buffer('ratio_mask_sa', mask_sa)
        
        num_query = len(self.multi_ratio)
        lengths = []
        for ratio in self.multi_ratio:
            lengths.append(self.frame_len // ratio)
        
        q_indices = torch.arange(num_query)
        kv_indices = torch.repeat_interleave(torch.arange(num_query), torch.tensor(lengths))
        mask_ca = (q_indices.unsqueeze(1) == kv_indices.unsqueeze(0)).float()
        mask_ca = mask_ca.unsqueeze(dim=0)
        self.register_buffer('ratio_mask_ca', mask_ca)
        
    def encode_visual(self, feat_image, feat_video):
        feat_image = self.image_proj(feat_image)
        feat_image = self.image_pos_embed(feat_image)
        feat_image, _ = self.image_encoder(feat_image, None, None, self.weight_token_image)
        
        if self.use_ML:
            feat_video_list = []
            for feat_video_ratio in feat_video:
                feat_video_ratio = self.video_proj(feat_video_ratio)
                feat_video_ratio = self.video_pos_embed(feat_video_ratio)
                feat_video_list.append(feat_video_ratio)
            
            feat_video = torch.cat(feat_video_list, dim=1)
            feat_video, _ = self.video_encoder(feat_video, self.ratio_mask_sa, self.ratio_mask_ca, self.weight_token_video)    
            
            return feat_image, feat_video
        
        else:
            feat_video = self.video_proj(feat_video)
            feat_video = self.video_pos_embed(feat_video)
            feat_video, _ = self.video_encoder(feat_video, None, None, self.weight_token)
        
            return feat_image, feat_video
        
    def encode_textual(self, query_feat, query_mask):
        query_mask_unsqueeze_1 = query_mask.unsqueeze(1)
        query_mask_unsqueeze_2 = query_mask.unsqueeze(2)
        
        query_image = self.query_image_proj(query_feat)
        query_image = self.query_image_pos_embed(query_image)
        query_image, _ = self.query_image_encoder(query_image, query_mask_unsqueeze_1)
        query_image_attn_weight = self.query_image_vector_mapping(query_image)
        query_image_attn_weight = F.softmax(
            mask_logits(query_image_attn_weight, query_mask_unsqueeze_2), dim=1)
        query_image = torch.einsum("blm,bld->bmd", query_image_attn_weight, query_image)
        query_image = query_image.squeeze()
        
        query_video = self.query_video_proj(query_feat)
        query_video = self.query_video_pos_embed(query_video)
        query_video, _ = self.query_video_encoder(query_video, query_mask_unsqueeze_1)
        query_video_attn_weight = self.query_video_vector_mapping(query_video)
        query_video_attn_weight = F.softmax(
            mask_logits(query_video_attn_weight, query_mask_unsqueeze_2), dim=1)
        query_video = torch.einsum("blm,bld->bmd", query_video_attn_weight, query_video)
        query_video = query_video.squeeze()
        
        query_end = self.encode_query(query_feat, query_mask)
        
        return query_image, query_video, query_end
        
    def get_image_pred(self, feat_image, query_image):
        image_pred, image_pred_unnorm = self.get_pred(query_image, feat_image, return_unnorm=True)
        
        return image_pred, image_pred_unnorm
    
    def get_video_pred(self, feat_video, query_video):
        video_pred, video_pred_unnorm = \
            self.get_pred(query_video, feat_video, return_unnorm=True)
            
        return video_pred, video_pred_unnorm
    
    def forward(self, batch):
        # w/o mean-pooling features
        feat_image = batch['frame_video_features_image']
        feat_video = batch['frame_video_features_video']
        
        # text features
        query_feat = batch['text_feat']
        query_mask = batch['text_mask']
        
        # (query-to-single-video)
        query_labels = batch['text_labels']
        # (video-to-multiple-query)
        label_dict = self.get_label_dict(query_labels)
        
        # align video
        with torch.no_grad():
            feat_video = self.align_video(feat_image, feat_video)
        
        # encode visual
        feat_image, feat_video = self.encode_visual(feat_image, feat_video)
        # encode textual
        query_image, query_video, query_end = self.encode_textual(query_feat, query_mask)
        # get prediction
        image_pred, image_pred_unnorm = self.get_image_pred(feat_image, query_image)
        video_pred, video_pred_unnorm = self.get_video_pred(feat_video, query_video)
        
        return [image_pred, image_pred_unnorm,
                video_pred, video_pred_unnorm,
                query_image, query_video, query_end,
                label_dict]


class GDB_v2(GDB_v1):
    def __init__(self, config):
        super(GDB_v2, self).__init__(config)    
        
        self.ratio = config['ratio']
        if config['clip_type'] == 'b32':
            self.dim = 512
        elif config['clip_type'] == 'l14':
            self.dim = 768
        
        encoder_dict = edict(
            query_dim = self.dim,
            key_dim = self.dim,
            value_dim = self.dim,
            hidden_dim = self.dim,
            num_attn_heads = config.n_heads,
            attn_dropout=config.drop,
            dropout=config.drop,
            ratio=self.ratio
            )
        
        self.encoder = nn.ModuleList([
            FeatCrossAttention_Video(encoder_dict),
            FeatCrossAttention_Video(encoder_dict),
        ])
        self.proj_video = LinearLayer(2304, self.dim, layer_norm=True, dropout=config.input_drop, relu=True)








def mask_logits(target, mask):
    return target * mask + (1 - mask) * (-1e10)





