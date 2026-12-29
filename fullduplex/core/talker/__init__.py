from .model import Talker, default_device


def load_talker(config_path, ckpt, codec=None):
    if default_device() == "mps":
        from .mlx_talker import MlxTalker

        return MlxTalker(config_path, ckpt, codec=codec)
    return Talker(config_path, ckpt, codec=codec)


__all__ = ["Talker", "load_talker"]
