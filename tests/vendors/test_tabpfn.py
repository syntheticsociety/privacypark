import pytest

from .abstract import AbstractActorTest


pytest.importorskip("tabpfn", reason="tabpfn not installed; run via `pixi run test-vendors` (env-tests-tabpfn)")


class TestTabPFNActor(AbstractActorTest):
    """Test suite for TabPFNActor."""

    provider = "tabpfn"

    @pytest.fixture
    def actor(self):
        return self.create_actor("tabpfn_unsupervised")
