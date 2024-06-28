from privacypark import generators

from . import attack, prepare
from .estimate_eps import PrivacyEstimatorManager


def run(cfg):
    prepare.run(cfg)
    generators.run(cfg, "membership_inference")
    attack.run(cfg)

    pem = PrivacyEstimatorManager.remote(cfg)
    pem.run.remote()
