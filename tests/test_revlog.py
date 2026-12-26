import json

import numpy as np
import pandas as pd
import pytest

from benchmark.__main__ import main
from benchmark.arena import scores
from benchmark.policies import FSRS, ScreenedTrace
from benchmark.revlog import load_revlog, replay


@pytest.mark.parametrize("ext", ["csv", "parquet"])
def test_native_anki_order_and_manual_rows_and_users(tmp_path, ext, capsys):
    path = tmp_path / ("reviews." + ext)
    frame = pd.DataFrame({"id": [86400000, 0, 0, 1, 172800000, 2], "cid": [5]*6,
                          "user_id": ["a","a","b","a","a","b"], "ease": [1,3,4,0,2,3],
                          "type": [1,0,0,4,2,0]})
    if ext == "csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    main(["revlog", str(path)])
    result = json.loads(capsys.readouterr().out)
    assert result["cards"] == 2 and result["reviews"] == 5
    assert result["skipped"] == 1 and result["test_events"] == 2
    for policy in (FSRS, ScreenedTrace):
        m = policy(2)
        m.update([0,1], np.zeros(2), [3,4])
        p1 = m.predict([1], np.array([2/86400000]))[0]
        m.update([0], np.array([1.]), [1])
        p0 = m.predict([0], np.array([2.]))[0]
        ll, rmse = scores([1,1], [p0,p1])
        assert result["models"][policy.name] == pytest.approx(dict(log_loss=ll, rmse=rmse))


def test_relative_export_same_day_and_timestamp_units(tmp_path):
    df = pd.DataFrame(dict(card_id=[1,1,1,1], rating=[3,2,1,4]))
    path = tmp_path / "example.csv"
    df.assign(timestamp=[1000,1000.5,87400,173800]).to_csv(path, index=False)
    actual = replay(load_revlog(path, unit="s"))
    df.assign(review_th=[1,2,3,4],elapsed_seconds=[-1,.5,86399.5,86400]).to_csv(path, index=False)
    assert replay(load_revlog(path)) == actual
    df.assign(review_th=[1,2,3,4],elapsed_days=[-1,0,1,1]).to_csv(path, index=False)
    assert replay(load_revlog(path))["test_events"] == 1


@pytest.mark.parametrize("content", [
    "cid,id,ease\n1,1,3\n1,1,4", "cid,id,ease\n1,2,3.5", "cid,id,ease\n1,,2",
    "cid,id,ease\n,1,3", "card_id,rating\n1,2", "cid,id,ease\n1,2,7",
    "card_id,rating,review_th,elapsed_days\n1,1,1,0\n1,2,2,-1",
])
def test_invalid_or_ambiguous_events_are_rejected(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_revlog(path)


def test_introductions_only_cannot_be_scored(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("id,cid,ease\n10,1,3\n11,2,3")
    with pytest.raises(ValueError):
        replay(load_revlog(path))
