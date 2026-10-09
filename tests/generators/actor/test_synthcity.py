import pandas as pd
import pytest

from privacypark.generators.actors.synthcity import SynthCityActor


class _GReaT:
    """synthcity's wrapper around be-great. Returns an empty frame when it cannot read any row."""

    device = "cpu"

    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows
        self.calls = 0

    def generate(self, count: int, **kwargs) -> pd.DataFrame:
        self.calls += 1
        return self.rows.head(count)


class _Data:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def dataframe(self) -> pd.DataFrame:
        return self.frame


class _GReaTPlugin:
    """Calls be-great again until it has enough rows, like synthcity's _safe_generate."""

    def __init__(self, rows: pd.DataFrame) -> None:
        self.model = _GReaT(rows)

    def generate(self, count: int, **kwargs) -> _Data:
        frames = []
        for _ in range(500):
            frames.append(self.model.generate(count))
            if sum(map(len, frames)) >= count:
                break
        return _Data(pd.concat(frames).head(count))


def test_great_stops_when_be_great_returns_no_rows() -> None:
    model = _GReaTPlugin(pd.DataFrame(columns=["a"]))

    with pytest.raises(RuntimeError, match="generates empty rows"):
        SynthCityActor("great").generate(model, 3)

    assert model.model.calls == 1


def test_great_returns_rows_and_can_generate_again() -> None:
    model = _GReaTPlugin(pd.DataFrame({"a": [1, 2, 3]}))
    actor = SynthCityActor("great")

    actor.generate(model, 2)
    generated = actor.generate(model, 3)

    pd.testing.assert_frame_equal(generated, pd.DataFrame({"a": [1, 2, 3]}))
    assert model.model.calls == 2
