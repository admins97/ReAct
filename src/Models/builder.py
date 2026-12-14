import os
import importlib
from easydict import EasyDict as EDict
import torch


def get_models(cfg):
    model_config = EDict(
        visual_input_size=cfg['visual_feat_dim'],
        query_input_size=cfg['q_feat_size'],
        hidden_size=cfg['hidden_size'],  # hidden dimension
        max_ctx_l=cfg['max_ctx_l'],
        max_desc_l=cfg['max_desc_l'],
        map_size=cfg['map_size'],
        input_drop=cfg['input_drop'],
        drop=cfg['drop'],
        n_heads=cfg['n_heads'],  # self-att heads
        initializer_range=cfg['initializer_range'],  # for linear layer
        margin=cfg['margin'],  # margin for ranking loss
        use_hard_negative=False,  # reset at each epoch
        hard_pool_size=cfg['hard_pool_size'],
        sft_factor=cfg['sft_factor'],
        sim_thr=cfg['sim_thr'],
        clip_type=cfg['clip_type'],
        ratio=cfg['ratio'],
        use_ML=cfg['use_ML'],
        multi_ratio=cfg['multi_ratio'],
        )
    
    
    mod = importlib.import_module('Models.ReAct.model')
    ModelCls = getattr(mod, cfg['method'])
    model = ModelCls(model_config)    
    if 'Inference' in cfg['method']:
        load_path = cfg['model_root'].replace('Inference', 'CMAD')
        load_path = os.path.join(load_path, 'best.ckpt')
        state_dict = torch.load(load_path, map_location="cpu")['state_dict']
        model.load_state_dict(state_dict, strict=False)

    elif 'GDB' in cfg['method']:
        load_path = cfg['model_root'].replace('GDB', 'CMAD')
        load_path = os.path.join(load_path, 'best.ckpt')
        state_dict = torch.load(load_path, map_location="cpu")['state_dict']
        model.load_state_dict(state_dict, strict=False)

    return model


