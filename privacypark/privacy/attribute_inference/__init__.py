from privacypark import generators
from privacypark.privacy.attribute_inference import adversaries
from privacypark.privacy.attribute_inference import prepare
from privacypark.privacy.attribute_inference import queries


def run(cfg):
    prepare.run(cfg)
    queries.run(cfg)
    generators.run(cfg, "attribute_inference")
    adversaries.run(cfg)
