"""Check sample counts and road lengths without downloading roads."""

import pandas as pd
import pytest
from click.testing import CliRunner

from gsview import sampling
from gsview.cli import main


@pytest.fixture
def roads(monkeypatch):
    frame = pd.DataFrame(
        {
            "lat": [19, 20],
            "lon": [73, 74],
            "segment_id": [1, 2],
            "osm_name": ["a", "b"],
            "osm_type": ["primary", "primary"],
            "length_m": [12, 30],
        }
    )
    monkeypatch.setattr(sampling, "get_roads_for_city", lambda *a, **kw: frame)
    return frame


def test_zero_samples_does_not_draw_the_default(roads):
    assert sampling.sample_city("delhi", n_samples=0).empty


@pytest.mark.parametrize("city, count", [("all", 3), ("delhi", 1)])
def test_sample_cli_keeps_lengths_and_counts(roads, city, count, tmp_path):
    path = tmp_path / "out.csv"
    result = CliRunner().invoke(
        main, ["sample", "--city", city, "-n", "1", "-o", str(path)]
    )
    assert result.exit_code == 0, result.output
    samples = pd.read_csv(path)
    assert len(samples) == count
    assert samples["city"].nunique() == count
    assert samples["length_m"].equals(
        samples["segment_id"].map(roads.set_index("segment_id")["length_m"])
    )


def test_empty_download_does_not_poison_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(sampling, "_fetch_roads_from_overpass", lambda *args: [])
    with pytest.raises(ValueError, match="No road segments"):
        sampling.sample_city("delhi", roads_dir=tmp_path)
    assert not list(tmp_path.glob("*.csv"))
