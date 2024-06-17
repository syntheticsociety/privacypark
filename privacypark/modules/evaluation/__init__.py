from privacypark import generators

from . import prepare


def run(cfg):
    prepare.run(cfg)
    generators.run(cfg, "evaluation")
