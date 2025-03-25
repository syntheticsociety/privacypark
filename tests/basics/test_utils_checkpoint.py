import pytest
import ray

from privacypark.utils import checkpoint


def test_checkpoint_sync_no_track(tmp_path):
    call_count = {"count": 0}

    @checkpoint()
    def sample():
        call_count["count"] += 1
        return "ran"

    result = sample()
    assert result is None
    # Ensure file not created when no track or _checkpoint
    assert call_count["count"] == 1

    # Re-run => still runs (no file to skip)
    result = sample()
    assert result is None
    assert call_count["count"] == 2


def test_checkpoint_sync_with_track(tmp_path):
    call_count = {"count": 0}
    checkpointed_file = tmp_path / "test.chk"

    @checkpoint(track="output_path")
    def sample(output_path):
        call_count["count"] += 1
        return "ran"

    # First run => file doesn't exist
    result = sample(output_path=checkpointed_file)
    assert result is None
    assert checkpointed_file.exists()
    assert call_count["count"] == 1

    # Second run => file exists => skip
    result = sample(output_path=checkpointed_file)
    assert result is None
    assert call_count["count"] == 1


def test_checkpoint_sync_conflict(tmp_path):
    call_count = {"count": 0}
    checkpointed_file = tmp_path / "override.chk"

    @checkpoint(track="foo")
    def sample(foo, _checkpoint=None):
        call_count["count"] += 1
        return "ran"

    with pytest.raises(ValueError):
        sample(foo="abc", _checkpoint=checkpointed_file)


def test_checkpoint_sync_missing_track_param():
    with pytest.raises(ValueError):
        @checkpoint(track="x")
        def sample(y):
            return "nope"


def test_checkpoint_ray_with_track(tmp_path):
    @ray.remote
    class Counter:
        def __init__(self):
            self.count = 0
        def increment(self):
            self.count += 1
        def get_counter(self):
            return self.count

    counter = Counter.remote()
    assert ray.get(counter.get_counter.remote()) == 0

    dest_file = tmp_path / "test_ray.csv"
    checkpointed_file = tmp_path / "test_ray.chk"

    @ray.remote
    @checkpoint(track="dest")
    def sample(dest):
        dest.touch()
        ray.get(counter.increment.remote())
        return "ran with ray"

    # First run => creates file
    assert not checkpointed_file.exists()
    result = ray.get(sample.remote(dest_file))
    assert result is None  # No return value captured
    assert checkpointed_file.exists()
    assert ray.get(counter.get_counter.remote()) == 1

    # Second run => file exists => skip
    result = ray.get(sample.remote(dest_file))
    assert result is None  # Still no return value captured
    assert checkpointed_file.exists()
    assert ray.get(counter.get_counter.remote()) == 1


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
