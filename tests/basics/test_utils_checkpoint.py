import pytest
import ray

from privacypark.utils import checkpoint


def test_checkpoint_sync_no__checkpoint(tmp_path):
    call_count = {"count": 0}

    @checkpoint()
    def sample():
        call_count["count"] += 1
        return "ran"

    result = sample()
    assert result is None
    # Ensure file not created when no _checkpoint
    assert call_count["count"] == 1

    # Re-run => still runs (no file to skip)
    result = sample()
    assert result is None
    assert call_count["count"] == 2


def test_checkpoint_sync_with_checkpoint_arg(tmp_path):
    call_count = {"count": 0}
    checkpointed_file = tmp_path / "manual.chk"

    @checkpoint()
    def sample(_checkpoint=None):
        call_count["count"] += 1
        return "manual"

    # First run => file doesn't exist
    result = sample(_checkpoint=checkpointed_file)
    assert result is None
    assert checkpointed_file.exists()
    assert call_count["count"] == 1

    # Second run => file exists => skip
    result = sample(_checkpoint=checkpointed_file)
    assert result is None
    assert call_count["count"] == 1
