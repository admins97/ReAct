import json
import torch
import torch.utils.data as data
import numpy as np
import re
import h5py
import os
import pickle
import math


def load_jsonl(filename):
    import json
    with open(filename, "r") as f:
        return [json.loads(l.strip("\n")) for l in f.readlines()]


def getVideoId(cap_id):
    vid_id = cap_id.split('#')[0]
    return vid_id


def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9]", " ", string)
    return string.strip().lower().split()


def read_video_ids(cap_file):
    video_ids_list = []
    with open(cap_file, 'r') as cap_reader:
        for line in cap_reader.readlines():
            cap_id, caption = line.strip().split(' ', 1)
            video_id = getVideoId(cap_id)
            if video_id not in video_ids_list:
                video_ids_list.append(video_id)
    return video_ids_list


def average_to_fixed_length(visual_input, map_size):
    visual_input = torch.from_numpy(visual_input)
    num_sample_clips = map_size
    num_clips = visual_input.shape[0]
    idxs = torch.arange(0, num_sample_clips + 1, 1.0) / num_sample_clips * num_clips

    idxs = torch.min(torch.round(idxs).long(), torch.tensor(num_clips - 1))

    new_visual_input = []

    for i in range(num_sample_clips):

        s_idx, e_idx = idxs[i].item(), idxs[i + 1].item()
        if s_idx < e_idx:
            new_visual_input.append(torch.mean(visual_input[s_idx:e_idx], dim=0))
        else:
            new_visual_input.append(visual_input[s_idx])
    new_visual_input = torch.stack(new_visual_input, dim=0).numpy()

    return new_visual_input


def uniform_feature_sampling(features, max_len):
    num_clips = features.shape[0]
    if max_len is None or num_clips <= max_len:
        return features
    idxs = np.arange(0, max_len + 1, 1.0) / max_len * num_clips
    idxs = np.round(idxs).astype(np.int32)
    idxs[idxs > num_clips - 1] = num_clips - 1
    new_features = []
    for i in range(max_len):
        s_idx, e_idx = idxs[i], idxs[i + 1]
        if s_idx < e_idx:
            new_features.append(np.mean(features[s_idx:e_idx], axis=0))
        else:
            new_features.append(features[s_idx])
    new_features = np.asarray(new_features)
    return new_features


def l2_normalize_np_array(np_array, eps=1e-5):
    """np_array: np.ndarray, (*, D), where the last dim will be normalized"""
    return np_array / (np.linalg.norm(np_array, axis=-1, keepdims=True) + eps)


def collate_train(data):
    """
    Build mini-batch tensors from a list of (video, caption) tuples.
    """
    # Sort a data list by caption length
    if data[0][1] is not None:
        data.sort(key=lambda x: len(x[1]), reverse=True)
    clip_video_feature_video, clip_video_feature_image, \
        frame_video_feature_video, frame_video_feature_image, \
            captions, idxs, cap_ids, video_ids, st, ed = zip(*data)

    # videos
    if isinstance(clip_video_feature_video[0], list):
        clip_videos_video = [torch.stack(col).float() for col in zip(*clip_video_feature_video)]
    else:
        clip_videos_video = torch.cat(clip_video_feature_video, dim=0).float()
    clip_videos_image = torch.cat(clip_video_feature_image, dim=0).float()
    
    if isinstance(frame_video_feature_video[0], list):
        frame_videos_video = [torch.stack(col).float() for col in zip(*frame_video_feature_video)]
    else:
        frame_videos_video = torch.cat(frame_video_feature_video, dim=0).float()
    frame_videos_image = torch.cat(frame_video_feature_image, dim=0).float()
    
    st = torch.tensor([item for sub in st for item in sub])
    ed = torch.tensor([item for sub in ed for item in sub])

    # captions
    feat_dim = captions[0][0].shape[-1]

    merge_captions = []
    all_lengths = []
    labels = []
    
    for index, caps in enumerate(captions):
        labels.extend(index for i in range(len(caps)))
        all_lengths.extend(len(cap) for cap in caps)
        merge_captions.extend(cap for cap in caps)

    target = torch.zeros(len(all_lengths), max(all_lengths), feat_dim)
    words_mask = torch.zeros(len(all_lengths), max(all_lengths))

    for index, cap in enumerate(merge_captions):
        end = all_lengths[index]
        target[index, :end, :] = cap[:end, :]
        words_mask[index, :end] = 1.0

    return dict(clip_video_features_video=clip_videos_video,
                clip_video_features_image=clip_videos_image,
                frame_video_features_video=frame_videos_video,
                frame_video_features_image=frame_videos_image,
                text_feat=target,
                text_mask=words_mask,
                text_labels=labels,
                st_indices=st,
                ed_indices=ed,
                )


def collate_frame_val(data):
    clip_video_feature_video, clip_video_feature_image, \
        frame_video_feature_video, frame_video_feature_image, \
            idxs, video_ids = zip(*data)

    # Merge videos (convert tuple of 1D tensor to 4D tensor)
    # videos
    if isinstance(clip_video_feature_video[0], list):
        clip_videos_video = [torch.stack(col).float() for col in zip(*clip_video_feature_video)]
    else:
        clip_videos_video = torch.cat(clip_video_feature_video, dim=0).float()
    clip_videos_image = torch.cat(clip_video_feature_image, dim=0).float()
    
    if isinstance(frame_video_feature_video[0], list):
        frame_videos_video = [torch.stack(col).float() for col in zip(*frame_video_feature_video)]
    else:
        frame_videos_video = torch.cat(frame_video_feature_video, dim=0).float()
    frame_videos_image = torch.cat(frame_video_feature_image, dim=0).float()
    
    return clip_videos_video, clip_videos_image, \
        frame_videos_video, frame_videos_image, \
            idxs, video_ids


def collate_text_val(data):
    if data[0][0] is not None:
        data.sort(key=lambda x: len(x[0]), reverse=True)
    captions, idxs, cap_ids, st, ed = zip(*data)

    st = torch.tensor(st, dtype=torch.int32)
    ed = torch.tensor(ed, dtype=torch.int32)

    if captions[0] is not None:
        # Merge captions (convert tuple of 1D tensor to 2D tensor)
        lengths = [len(cap) for cap in captions]
        target = torch.zeros(len(captions), max(lengths), captions[0].shape[-1])
        words_mask = torch.zeros(len(captions), max(lengths))
        for i, cap in enumerate(captions):
            end = lengths[i]
            target[i, :end] = cap[:end]
            words_mask[i, :end] = 1.0
    else:
        target = None
        lengths = None
        words_mask = None

    return target, words_mask, idxs, cap_ids, st, ed


class Dataset4PRVR(data.Dataset):
    """
    Load captions and video frame features by pre-trained CNN model.
    """

    def __init__(self, cap_file, video_feat, image_feat, text_feat_path, cfg, 
                 video2frames=None, 
                 path_query_json=None,
                 ratio=1):
        # Captions
        self.cfg = cfg
        self.captions = {}
        self.cap_ids = []
        self.video_ids = []
        self.vid_caps = {}
        self.video2frames = video2frames
        self.ratio = ratio
        with open(cap_file, 'r') as cap_reader:
            for line in cap_reader.readlines():
                cap_id, caption = line.strip().split(' ', 1)
                video_id = getVideoId(cap_id)
                self.captions[cap_id] = caption
                self.cap_ids.append(cap_id)
                if video_id not in self.video_ids:
                    self.video_ids.append(video_id)

                if video_id in self.vid_caps:
                    self.vid_caps[video_id].append(cap_id)

                else:
                    self.vid_caps[video_id] = []
                    self.vid_caps[video_id].append(cap_id)

        self.image_feat = h5py.File(image_feat, 'r')
        if self.cfg['use_ML']:
            video_feat_list = []
            for video_feat_idx in video_feat:
                video_feat_list.append(h5py.File(video_feat_idx, 'r'))
            self.video_feat = video_feat_list
        else:
            self.video_feat = h5py.File(video_feat, 'r')
        self.cap2queryinfo = None
        self.use_st_ed = False
        if path_query_json is not None:
            query_json = load_jsonl(path_query_json)
            self.cap2queryinfo = {}

            if cfg['dataset_name'] == 'qvhighlight':
                for i in range(len(query_json)):
                    one_data = query_json[i]
                    cap = one_data['query'].rstrip()
                    # self.cap2queryinfo[cap] = [one_data['duration'], one_data['ts'][0], one_data['ts'][1]]
            else:
                for i in range(len(query_json)):
                    one_data = query_json[i]
                    cap = one_data['desc'].rstrip()
                    self.cap2queryinfo[cap] = [one_data['duration'], one_data['ts'][0], one_data['ts'][1]]

            self.use_st_ed = True

        self.text_feat_path = text_feat_path

        self.map_size = cfg['map_size']
        self.max_ctx_len = cfg['max_ctx_l']
        self.max_desc_len = cfg['max_desc_l']
        self.dataset_name = cfg['dataset_name']

        self.open_file = False
        self.length = len(self.vid_caps)

    def __getitem__(self, index):

        if self.open_file:
            self.open_file = True
        else:
            self.text_feat = h5py.File(self.text_feat_path, 'r')
            self.open_file = True

        video_id = self.video_ids[index]
        cap_ids = self.vid_caps[video_id]

        # video
        if self.dataset_name == 'activitynet':
            video_id = video_id[2:]
        
        if self.cfg['use_ML']:
            clip_video_feature_video = []
            frame_video_feature_video = []
            for idx, ratio in enumerate(self.cfg['multi_ratio']):
                frame_vecs_video_ratio = self.video_feat[idx][video_id][...]
                
                clip_video_feature_video_ratio = average_to_fixed_length(frame_vecs_video_ratio, (self.map_size // 4) // ratio)
                clip_video_feature_video_ratio = l2_normalize_np_array(clip_video_feature_video_ratio)
                clip_video_feature_video_ratio = torch.from_numpy(clip_video_feature_video_ratio)
                clip_video_feature_video.append(clip_video_feature_video_ratio)
                
                frame_video_feature_video_ratio = average_to_fixed_length(frame_vecs_video_ratio, self.map_size // ratio)
                frame_video_feature_video_ratio = l2_normalize_np_array(frame_video_feature_video_ratio)
                frame_video_feature_video_ratio = torch.from_numpy(frame_video_feature_video_ratio)
                frame_video_feature_video.append(frame_video_feature_video_ratio)
        else:
            frame_vecs_video = self.video_feat[video_id][...]
            
            clip_video_feature_video = average_to_fixed_length(frame_vecs_video, (self.map_size // 4) // self.ratio)
            clip_video_feature_video = l2_normalize_np_array(clip_video_feature_video)
            clip_video_feature_video = torch.from_numpy(clip_video_feature_video).unsqueeze(0)

            frame_video_feature_video = average_to_fixed_length(frame_vecs_video, self.map_size // self.ratio)
            frame_video_feature_video = l2_normalize_np_array(frame_video_feature_video)
            frame_video_feature_video = torch.from_numpy(frame_video_feature_video).unsqueeze(0)
        
        frame_vecs_image = self.image_feat[video_id][...]
        
        clip_video_feature_image = average_to_fixed_length(frame_vecs_image, self.map_size // 4)
        clip_video_feature_image = l2_normalize_np_array(clip_video_feature_image)
        clip_video_feature_image = torch.from_numpy(clip_video_feature_image).unsqueeze(0)
        
        frame_video_feature_image = average_to_fixed_length(frame_vecs_image, self.map_size)
        frame_video_feature_image = l2_normalize_np_array(frame_video_feature_image)
        frame_video_feature_image = torch.from_numpy(frame_video_feature_image).unsqueeze(0)

        sts, eds = [], []
        for _ in range(len(cap_ids)):
            st, ed = 0., 0.
            sts.append(st)
            eds.append(ed)
        
        # text
        cap_tensors = []
        for cap_id in cap_ids:
            cap_feat = self.text_feat[cap_id][...]
            cap_tensor = torch.from_numpy(l2_normalize_np_array(cap_feat))[:self.max_desc_len]
            cap_tensors.append(cap_tensor)
        
        return clip_video_feature_video, clip_video_feature_image, \
            frame_video_feature_video, frame_video_feature_image, \
                cap_tensors, index, cap_ids, video_id, sts, eds

    def __len__(self):
        return self.length


class VisDataSet4PRVR(data.Dataset):
    def __init__(self, video_feat, image_feat, video2frames, cfg, 
                 video_ids=None, 
                 ratio=1):
        self.cfg = cfg
        self.image_feat = h5py.File(image_feat, 'r')
        if self.cfg['use_ML']:
            video_feat_list = []
            for video_feat_idx in video_feat:
                video_feat_list.append(h5py.File(video_feat_idx, 'r'))
            self.video_feat = video_feat_list
        else:
            self.video_feat = h5py.File(video_feat, 'r')
        self.video2frames = video2frames
        self.ratio = ratio

        if video_ids is not None:
            self.video_ids = video_ids
        else:
            self.video_ids = video2frames.keys()

        self.length = len(self.video_ids)
        self.map_size = cfg['map_size']
        self.max_ctx_len = cfg['max_ctx_l']
        self.dataset_name = cfg['dataset_name']

    def __getitem__(self, index):
        video_id = self.video_ids[index]
        if self.dataset_name == 'activitynet':
            video_id = video_id[2:]
            
        if self.cfg['use_ML']:
            clip_video_feature_video = []
            frame_video_feature_video = []
            for idx, ratio in enumerate(self.cfg['multi_ratio']):
                frame_vecs_video_ratio = self.video_feat[idx][video_id][...]
                
                clip_video_feature_video_ratio = average_to_fixed_length(frame_vecs_video_ratio, (self.map_size // 4) // ratio)
                clip_video_feature_video_ratio = l2_normalize_np_array(clip_video_feature_video_ratio)
                clip_video_feature_video_ratio = torch.from_numpy(clip_video_feature_video_ratio)
                clip_video_feature_video.append(clip_video_feature_video_ratio)
                
                frame_video_feature_video_ratio = average_to_fixed_length(frame_vecs_video_ratio, self.map_size // ratio)
                frame_video_feature_video_ratio = l2_normalize_np_array(frame_video_feature_video_ratio)
                frame_video_feature_video_ratio = torch.from_numpy(frame_video_feature_video_ratio)
                frame_video_feature_video.append(frame_video_feature_video_ratio)
            
        else:
            frame_vecs_video = self.video_feat[video_id][...]
            
            clip_video_feature_video = average_to_fixed_length(frame_vecs_video, (self.map_size // 4) // self.ratio)
            clip_video_feature_video = l2_normalize_np_array(clip_video_feature_video)
            clip_video_feature_video = torch.from_numpy(clip_video_feature_video).unsqueeze(0)
            
            frame_video_feature_video = average_to_fixed_length(frame_vecs_video, self.map_size // self.ratio)
            frame_video_feature_video = l2_normalize_np_array(frame_video_feature_video)
            frame_video_feature_video = torch.from_numpy(frame_video_feature_video).unsqueeze(0)
                    
        frame_vecs_image = self.image_feat[video_id][...]

        clip_video_feature_image = average_to_fixed_length(frame_vecs_image, self.map_size // 4)
        clip_video_feature_image = l2_normalize_np_array(clip_video_feature_image)
        clip_video_feature_image = torch.from_numpy(clip_video_feature_image).unsqueeze(0)
        
        frame_video_feature_image = average_to_fixed_length(frame_vecs_image, self.map_size)
        frame_video_feature_image = l2_normalize_np_array(frame_video_feature_image)
        frame_video_feature_image = torch.from_numpy(frame_video_feature_image).unsqueeze(0)
        
        return clip_video_feature_video, clip_video_feature_image, \
            frame_video_feature_video, frame_video_feature_image, \
                index, video_id

    def __len__(self):
        return self.length


class TxtDataSet4PRVR(data.Dataset):
    """
    Load captions
    """

    def __init__(self, cap_file, text_feat_path, cfg, path_query_json=None):
        # Captions
        self.cfg = cfg
        self.captions = {}
        self.cap_ids = []
        with open(cap_file, 'r') as cap_reader:
            for line in cap_reader.readlines():
                cap_id, caption = line.strip().split(' ', 1)
                self.captions[cap_id] = caption
                self.cap_ids.append(cap_id)
        self.text_feat_path = text_feat_path
        self.max_desc_len = cfg['max_desc_l']
        self.open_file = False
        self.length = len(self.cap_ids)
        self.max_ctx_len = cfg['max_ctx_l']
        self.cap2queryinfo = None
        self.use_st_ed = False
        if path_query_json is not None:
            query_json = load_jsonl(path_query_json)
            self.cap2queryinfo = {}

            if cfg['dataset_name'] == 'qvhighlight':
                for i in range(len(query_json)):
                    one_data = query_json[i]
                    cap = one_data['query'].rstrip()
                    # self.cap2queryinfo[cap] = [one_data['duration'], one_data['ts'][0], one_data['ts'][1]]
            else:
                for i in range(len(query_json)):
                    one_data = query_json[i]
                    cap = one_data['desc'].rstrip()
                    self.cap2queryinfo[cap] = [one_data['duration'], one_data['ts'][0], one_data['ts'][1]]
            self.use_st_ed = True

    def __getitem__(self, index):
        cap_id = self.cap_ids[index]
        if self.open_file:
            self.open_file = True
        else:
            self.text_feat = h5py.File(self.text_feat_path, 'r')
            self.open_file = True

        cap_feat = self.text_feat[cap_id][...]

        cap_tensor = torch.from_numpy(l2_normalize_np_array(cap_feat))[:self.max_desc_len]
        if self.cfg['dataset_name'] == 'qvhighlight':
            st, ed = 0., 0.
        elif self.cap2queryinfo is None:
            st, ed = 0., 0.
        else:
            du, st, ed = self.cap2queryinfo[self.captions[cap_id]]

            if math.ceil(st) * 3 < self.max_ctx_len:
                st = int(math.floor(st * 3))
                ed = int(math.ceil(ed * 3))

            else:
                st = int(math.floor(st / du * self.max_ctx_len))
                ed = int(math.ceil(ed / du * self.max_ctx_len))

        return cap_tensor, index, cap_id, st, ed

    def __len__(self):
        return self.length


if __name__ == '__main__':
    pass


