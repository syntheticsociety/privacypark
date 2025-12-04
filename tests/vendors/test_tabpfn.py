import pytest

from privacypark.generators.actor import TabPFNActor

from .abstract import AbstractActorTest


class TestTabPFNActor(AbstractActorTest):
    """Test suite for TabPFNActor."""

    runtime_env: dict = {"pixi": {"env": "env-tabpfn"}}
    actor_class = TabPFNActor
    num_gpus = 0.5  # Use half a GPU as specified in the actor definition

    @pytest.fixture
    def actor(self, ray_session):
        return self.create_actor("tabpfn_unsupervised")
