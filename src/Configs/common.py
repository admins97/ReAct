import os
from pathlib import Path


def get_base_cfg():
    cfg = {}
    
    # Path settings
    cfg['root'] = Path(__file__).resolve().parent.parent
    cfg['data_root'] = '/path/to/dataset'
    cfg['seed'] = 9527

    # Features (Common defaults)
    cfg['visual_feature'] = 'clipsf'
    cfg['map_size'] = 128
    cfg['clip_scale_w'] = 0.5
    cfg['frame_scale_w'] = 0.5
    cfg['sim_thr'] = 0.5
    cfg['sft_factor'] = 0.09

    # Dataset defaults
    cfg['num_workers'] = 16
    cfg['pin_memory'] = True
    cfg['batchsize'] = 128

    # Optimizer defaults
    cfg['lr'] = 0.0003
    cfg['lr_warmup_proportion'] = 0.01
    cfg['wd'] = 0.01
    cfg['margin'] = 0.2

    # Training defaults
    cfg['n_epoch'] = 100
    cfg['max_es_cnt'] = 10
    cfg['hard_negative_start_epoch'] = 20
    cfg['hard_pool_size'] = 20
    cfg['use_hard_negative'] = False
    cfg['loss_factor'] = [0.05, 0.04, 8e-5, 0.09]
    cfg['neg_factor'] = [0.15, 32, 1]
    cfg['vl_coef'] = 0.1

    # Eval defaults
    cfg['eval_query_bsz'] = 50
    cfg['eval_context_bsz'] = 100

    # Model Architecture defaults
    cfg['max_desc_l'] = 77
    cfg['max_ctx_l'] = 128
    cfg['sub_feat_size'] = 768
    cfg['visual_feat_dim'] = 768
    cfg['q_feat_size'] = 768
    cfg['max_position_embeddings'] = 300
    cfg['hidden_size'] = 384
    cfg['n_heads'] = 4
    cfg['drop'] = 0.2
    cfg['initializer_range'] = 0.02

    return cfg