from privacypark import generators

from . import attack
from . import prepare


def run(cfg):
    prepare.run(cfg)
    generators.run(cfg, "membership_inference")
    attack.run(cfg)