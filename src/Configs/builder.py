def get_configs(dataset_name):
    if dataset_name in ['tvr']:
        import Configs.tvr as tvr
        return tvr.get_cfg_defaults()
    elif dataset_name in ['activitynet']:
        import Configs.activitynet as activitynet
        return activitynet.get_cfg_defaults()
    elif dataset_name in ['charades']:
        import Configs.charades as charades
        return charades.get_cfg_defaults()
    elif dataset_name in ['qvhighlight']:
        import Configs.qvhighlight as qvhighlight
        return qvhighlight.get_cfg_defaults()