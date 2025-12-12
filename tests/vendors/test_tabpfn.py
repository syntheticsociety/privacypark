import pytest

from .abstract import AbstractActorTest


class TestTabPFNActor(AbstractActorTest):
    """Test suite for TabPFNActor."""

    provider = "tabpfn"

    @pytest.fixture
    def actor(self, ray_session):
        return self.create_actor("tabpfn_unsupervised")
