"""Expected errors remain identifiable through task wrappers."""

from privacypark.core.exceptions import ExceptionGroup, ModelNotFoundError, is_expected_failure


def test_expected_failure() -> None:
    assert is_expected_failure(ModelNotFoundError("model"))
    assert not is_expected_failure(ValueError("unforeseen"))


def test_wrapped_failures() -> None:
    ours = ModelNotFoundError("model")
    theirs = ValueError("unforeseen")
    assert is_expected_failure(ExceptionGroup("all ours", [ours, ModelNotFoundError("other")]))
    assert not is_expected_failure(ExceptionGroup("mixed", [ours, theirs]))

    wrapped = RuntimeError("Task failed")
    wrapped.__cause__ = ExceptionGroup("subtasks", [ours])
    assert is_expected_failure(wrapped)
    wrapped.__cause__ = theirs
    assert not is_expected_failure(wrapped)
    assert not is_expected_failure(RuntimeError("no cause"))
