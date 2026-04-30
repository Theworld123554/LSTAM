import argparse
import yaml
import os

def get_parser():
    config_dir = os.path.dirname(os.path.abspath(__file__))
    default_config = os.path.join(config_dir, 'evuav.yaml')
    parser = argparse.ArgumentParser(description='Event Point Cloud Segmentation')
    parser.add_argument('--config', default=default_config, type=str, help='path to config file')
    parser.add_argument('--gpus', default=1, type=int, help='number of GPUs used by train.py')

    args_cfg = parser.parse_args()
    assert args_cfg.config is not None
    config_path = args_cfg.config
    if not os.path.isabs(config_path):
        config_path = os.path.abspath(config_path)
    args_cfg.config = config_path
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.CLoader)
    for key in config:
        for k, v in config[key].items():
            setattr(args_cfg, k, v)
    return args_cfg

cfg = get_parser()


