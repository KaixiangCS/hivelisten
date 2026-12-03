import pandas as pd

from src.config import load_config
from src.data.clips import build_clips, split_groups
from src.data.validate import check_manifest

CFG = load_config()


def make_manifest():
    rows = []
    for hive, folder in [("Hive1", "Hive1_12_06_2018"), ("Hive3", "Hive3_28_07_2017")]:
        for label in ["active", "missing queen"]:
            for hour in ["08", "20"]:
                name = f"{hive} {label}____{hour}_00_00"
                rows.append({"name": name, "folder": folder, "hive": hive, "sample_rate": 32000, "channels": 2,
                             "seconds": 130, "path": name + ".wav", "label": label})
    return pd.DataFrame(rows)


def test_good_data_passes_the_check():
    assert check_manifest(make_manifest(), CFG)["passed"]


def test_unknown_label_fails_the_check():
    manifest = make_manifest()
    manifest.loc[0, "label"] = "swarming"
    assert not check_manifest(manifest, CFG)["passed"]


def test_missing_column_fails_the_check():
    report = check_manifest(make_manifest().drop(columns="seconds"), CFG)
    assert not report["passed"]
    assert report["missing_columns"] == ["seconds"]


def test_recordings_are_cut_into_whole_clips():
    manifest = make_manifest()
    manifest.loc[0, "label"] = None
    clips = build_clips(manifest, CFG)
    assert len(clips) == 14
    assert sorted(clips["start"].unique()) == [0, 60]
    assert set(clips["y"]) == {0, 1}


def test_groups_do_not_share_recordings():
    clips = build_clips(make_manifest(), CFG)
    train, val, test = split_groups(clips, ["Hive3"], CFG)
    assert (train.astype(int) + val.astype(int) + test.astype(int) == 1).all()
    names = [set(clips[group]["name"]) for group in (train, val, test)]
    assert not names[0] & names[1]
    assert not names[0] & names[2]
    assert not names[1] & names[2]
    assert set(clips[test]["hive"]) == {"Hive1"}