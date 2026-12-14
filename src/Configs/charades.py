from Configs.common import get_base_cfg


def get_cfg_defaults():
    cfg = get_base_cfg()
    
    # Features
    cfg['sft_factor'] = 0.6

    # Optimizer
    cfg['lr'] = 0.0002
    cfg['lr_warmup_proportion'] = 0.01
    cfg['wd'] = 0.01
    cfg['margin'] = 0.2

    # Training
    cfg['loss_factor'] = [0.02, 0.04, 0.003, 0.1]
    cfg['neg_factor'] = [0.2, 32, 1]
    cfg['vl_coef'] = 0.1

    # Model Architecture
    cfg['input_drop'] = 0.25
    cfg['drop'] = 0.25
        
    return cfg