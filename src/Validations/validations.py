import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import defaultdict

import numpy as np
import logging
import torch.backends.cudnn as cudnn
import os
import pickle

from tqdm import tqdm
import torch

from Utils.utils import gpu
import json


def get_gt(video_metas, query_metas):
    v2t_gt = []
    for vid_id in video_metas:
        v2t_gt.append([])
        for i, query_id in enumerate(query_metas):
            if query_id.split('#', 1)[0] == vid_id:
                v2t_gt[-1].append(i)

    t2v_gt = {}
    for i, t_gts in enumerate(v2t_gt):
        for t_gt in t_gts:
            t2v_gt.setdefault(t_gt, [])
            t2v_gt[t_gt].append(i)

    return v2t_gt, t2v_gt


def get_gt_act(video_metas, query_metas):
    v2t_gt = []
    for vid_id in video_metas:
        v2t_gt.append([])
        for i, query_id in enumerate(query_metas):
            if query_id.split('#', 1)[0][2:] == vid_id:

                v2t_gt[-1].append(i)
    t2v_gt = {}
    for i, t_gts in enumerate(v2t_gt):
        for t_gt in t_gts:
            t2v_gt.setdefault(t_gt, [])
            t2v_gt[t_gt].append(i)

    return v2t_gt, t2v_gt


def eval_q2m(scores, q2m_gts):

    n_q, n_m = scores.shape

    gt_ranks = torch.zeros((n_q), dtype=torch.int32).cuda()
    aps = torch.zeros(n_q).cuda()
    for i in range(n_q):
        s = scores[i]
        sorted_idxs = torch.argsort(s)
        rank = n_m + 1
        tmp_set = []
        for k in q2m_gts[i]:
            tmp = torch.where(sorted_idxs == k)[0][0] + 1
            if tmp < rank:
                rank = tmp

        gt_ranks[i] = rank

    # compute metrics
    r1 = 100.0 * len(torch.where(gt_ranks <= 1)[0]) / n_q
    r5 = 100.0 * len(torch.where(gt_ranks <= 5)[0]) / n_q
    r10 = 100.0 * len(torch.where(gt_ranks <= 10)[0]) / n_q
    r100 = 100.0 * len(torch.where(gt_ranks <= 100)[0]) / n_q

    return (r1, r5, r10, r100)

class validations(nn.Module):
    def __init__(self, cfg):
        super(validations, self).__init__()
        self.cfg = cfg

    def forward(self, model, context_dataloader, query_eval_loader, logger):

        model.eval()

        context_info = self.compute_context_info(model, context_dataloader)
        if 'GDB' in self.cfg['method']:
            scores, query_metas, frame_scores, clip_scores = self.compute_qry2ctx_info(model, query_eval_loader, context_info)
        else: 
            scores, query_metas = self.compute_qry2ctx_info(model, query_eval_loader, context_info)
        video_metas = context_info['video_metas']

        if self.cfg['dataset_name'] == 'activitynet':
            _, t2v_gt = get_gt_act(video_metas, query_metas)
        else:
            _, t2v_gt = get_gt(video_metas, query_metas)
        
        t2v_r1, t2v_r5, t2v_r10, t2v_r100 = eval_q2m(-1 * scores, t2v_gt)
        t2v_rsum = 0
        t2v_rsum += (t2v_r1 + t2v_r5 + t2v_r10 + t2v_r100)
        if 'GDB' in self.cfg['method']:
            clip_t2v_r1, clip_t2v_r5, clip_t2v_r10, clip_t2v_r100 = eval_q2m(-1 * clip_scores, t2v_gt)
            clip_t2v_rsum = 0
            clip_t2v_rsum += (clip_t2v_r1 + clip_t2v_r5 + clip_t2v_r10 + clip_t2v_r100)

            frame_t2v_r1, frame_t2v_r5, frame_t2v_r10, frame_t2v_r100 = eval_q2m(-1 * frame_scores, t2v_gt)
            frame_t2v_rsum = 0
            frame_t2v_rsum += (frame_t2v_r1 + frame_t2v_r5 + frame_t2v_r10 + frame_t2v_r100)

            return [t2v_r1, t2v_r5, t2v_r10, t2v_r100, t2v_rsum], [clip_t2v_r1, clip_t2v_r5, clip_t2v_r10, clip_t2v_r100, clip_t2v_rsum], [frame_t2v_r1, frame_t2v_r5, frame_t2v_r10, frame_t2v_r100, frame_t2v_rsum]
        else:
            return [t2v_r1, t2v_r5, t2v_r10, t2v_r100, t2v_rsum]
    
    def compute_qry2ctx_info(self, model, query_eval_loader, ctx_info):
        with torch.no_grad():
            query_metas = []
            scores_list = []
            frame_scores = []
            clip_scores = []
            feat_image_list = ctx_info["feat_image"]
            feat_video_list = ctx_info["feat_video"]
            if 'CMAD' in self.cfg['method']:
                feat_image = []
                feat_video = []
                for feat_image_idx, feat_video_idx in zip(feat_image_list, feat_video_list):                
                    feat_video_idx = model.align_video(feat_image_idx, feat_video_idx)
                    if self.cfg['use_ML']:
                        feat_video_idx = torch.cat(feat_video_idx, dim=1)
                    feat_video.append(feat_video_idx)
                feat_video = torch.cat(feat_video, dim=0)
            
            if 'GDB' in self.cfg['method']:
                feat_image = []
                feat_video = []
                for feat_image_idx, feat_video_idx_ in zip(feat_image_list, feat_video_list):                    
                    feat_video_idx = model.align_video(feat_image_idx, feat_video_idx_)
                    feat_image_idx, feat_video_idx = model.encode_visual(feat_image_idx, feat_video_idx)
                    feat_image.append(feat_image_idx)
                    feat_video.append(feat_video_idx)
                    
                feat_image = torch.cat(feat_image, dim=0)
                feat_video = torch.cat(feat_video, dim=0)                
                
            for idx, batch in tqdm(enumerate(query_eval_loader), 
                                desc="Computing q embedding",
                                total=len(query_eval_loader)):
                batch = gpu(batch)
                query_metas.extend(batch[-3])
                query_feat, query_mask = batch[0], batch[1]
                
                if 'CMAD' in self.cfg['method']:
                    query_end = model.encode_query(query_feat, query_mask)
                    scores = model.get_pred(query_end, feat_video)
                
                if 'GDB' in self.cfg['method']:
                    query_image, query_video, query_end = model.encode_textual(query_feat, query_mask)
                    image_pred, _ = model.get_image_pred(feat_image, query_image)
                    video_pred, _ = model.get_video_pred(feat_video, query_video)
                    scores = self.cfg['frame_scale_w'] * image_pred + self.cfg['clip_scale_w'] * video_pred
                
                scores_list.append(scores)
                if 'GDB' in self.cfg['method']:
                    frame_scores.append(image_pred)
                    clip_scores.append(video_pred)
                    
            scores = torch.cat(scores_list, dim=0)
            if 'GDB' in self.cfg['method']:
                frame_scores = torch.cat(frame_scores, dim=0)
                clip_scores = torch.cat(clip_scores, dim=0)
            
                return scores, query_metas, frame_scores, clip_scores
            else:
                return scores, query_metas

    def compute_context_info(self, model, context_dataloader):
        
        metas = []
        feat_image_list = []
        feat_video_list = []
        for idx, batch in tqdm(enumerate(context_dataloader), 
                            desc="Computing query2video scores",
                            total=len(context_dataloader)):
            batch = gpu(batch)
            metas.extend(batch[-1])
            feat_image = batch[3]
            feat_video = batch[2]
            
            feat_image_list.append(feat_image)
            feat_video_list.append(feat_video)
            
        return dict(
            video_metas=metas,
            feat_image=feat_image_list,
            feat_video=feat_video_list,
        )
        
    