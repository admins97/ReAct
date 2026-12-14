from Configs.common import get_base_cfg


def get_cfg_defaults():
    cfg = get_base_cfg()
    
    # Features
    cfg['sim_thr'] = 0.5
    cfg['sft_factor'] = 0.09
    
    # Optimizer
    cfg['lr'] = 0.0003
    cfg['lr_warmup_proportion'] = 0.01
    cfg['wd'] = 0.01
    cfg['margin'] = 0.2
    
    # Training
    cfg['loss_factor'] = [0.05, 0.04, 8e-5, 0.1]
    cfg['neg_factor'] = [0.15, 32, 1]
    cfg['input_drop'] = cfg['drop'] = 0.2
    
    return cfg