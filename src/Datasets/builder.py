import os
from torch.utils.data import DataLoader

from Utils.basic_utils import BigFile, read_dict
from Datasets.data_provider import Dataset4PRVR, VisDataSet4PRVR, TxtDataSet4PRVR, \
    collate_train, collate_frame_val, collate_text_val, read_video_ids


def get_datasets(cfg):
    data_root = cfg['data_root']
    dataset_name = cfg['dataset_name']
    clip_type = cfg['clip_type']
    use_ML = cfg['use_ML']
    if use_ML:
        ratio = cfg['multi_ratio']
    else:
        ratio = cfg['ratio']
        
    cap_file = {
        'train': 'caption_train.txt',
        'val': 'caption_val.txt',
    }

    caption_files = {x: os.path.join(data_root, dataset_name, 'TextData', cap_file[x]) for x in cap_file}
    if use_ML:
        video_feats = []
        for ratio_i in ratio:
            video_feats.append(
                os.path.join(data_root, dataset_name, 'FeatureData', 'slowfast_ratio_{}.h5'.format(ratio_i))
                )
    else:
        video_feats = os.path.join(data_root, dataset_name, 'FeatureData', 'slowfast_ratio_{}.h5'.format(ratio))
    if clip_type == 'b32':
        image_feats = os.path.join(data_root, dataset_name, 'FeatureData', 'clip_b32.h5')
        text_feat_path = os.path.join(data_root, dataset_name, 'TextData', 'clip_b32.h5')
        cfg['visual_feat_dim'] = 512
        cfg['q_feat_size'] = 512
    elif clip_type == 'l14':
        image_feats = os.path.join(data_root, dataset_name, 'FeatureData', 'clip_l14.h5')
        text_feat_path = os.path.join(data_root, dataset_name, 'TextData', 'clip_l14.h5')
        cfg['visual_feat_dim'] = 768
        cfg['q_feat_size'] = 768
    video2frames = None

    query_json_dir = os.path.join(data_root, dataset_name, 'split')
    if os.path.exists(query_json_dir):
        train_dataset = Dataset4PRVR(caption_files['train'], video_feats, image_feats, text_feat_path, cfg,
                                     video2frames=video2frames,
                                     path_query_json=os.path.join(query_json_dir, 'train_release.jsonl'),
                                     ratio=ratio)
        val_text_dataset = TxtDataSet4PRVR(caption_files['val'], text_feat_path, cfg,
                                           path_query_json=os.path.join(query_json_dir, 'val_release.jsonl'))
    else:
        train_dataset = Dataset4PRVR(caption_files['train'], video_feats, image_feats, text_feat_path, cfg,
                                     video2frames=video2frames,
                                     path_query_json=None,
                                     ratio=ratio)
        val_text_dataset = TxtDataSet4PRVR(caption_files['val'], text_feat_path, cfg,
                                           path_query_json=None)
        
    val_video_ids_list = read_video_ids(caption_files['val'])
    val_video_dataset = VisDataSet4PRVR(video_feats, image_feats, video2frames, cfg, 
                                        video_ids=val_video_ids_list, 
                                        ratio=ratio)

    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=cfg['batchsize'],
                              shuffle=True,
                              pin_memory=cfg['pin_memory'],
                              num_workers=cfg['num_workers'],
                              collate_fn=collate_train)
    context_dataloader = DataLoader(val_video_dataset,
                                    collate_fn=collate_frame_val,
                                    batch_size=cfg['eval_context_bsz'],
                                    num_workers=cfg['num_workers'],
                                    shuffle=False,
                                    pin_memory=cfg['pin_memory'])
    query_eval_loader = DataLoader(val_text_dataset,
                                   collate_fn=collate_text_val,
                                   batch_size=cfg['eval_query_bsz'],
                                   num_workers=cfg['num_workers'],
                                   shuffle=False,
                                   pin_memory=cfg['pin_memory'])
    
    return cfg, train_loader, context_dataloader, query_eval_loader