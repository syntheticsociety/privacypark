from privacypark import generators

from . import attack, estimate_eps, prepare


def run(cfg):
    prepare.run(cfg)
    generators.run(cfg, "membership_inference")
    estimate_eps.run(cfg)
    attack.run(cfg)
    