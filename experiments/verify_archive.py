"""Cross-check the published tables without loading a model or training data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SUP = HERE / "supplementary"
DYN = HERE / "repeated_separations"
ROOT = HERE.parent


def results(folder, name):
    return pd.read_csv(folder / "results" / f"{name}.csv")


def check_classifier():
    windows = pd.read_csv(SUP / "windows.csv")
    trial = windows.dataset + ":" + windows.trial_id
    assert len(windows) == 2482 and trial.nunique() == 12
    subset = windows.index[windows.orig_id.notna()]
    assert len(subset) == 1042
    original = pd.read_csv(SUP / "frozen_windows.csv")
    assert len(original) == 156 and original.correct.sum() == 154
    assert (original.overlap > 0).sum() == 151 and (original.sampled > 0).sum() == 135
    pred = results(SUP, "cv_predictions")
    summary = results(SUP, "cv_seed").set_index(["mode", "seed"])
    assert len(summary) == 12 and len(pred) == (2482 * 3 + 1042) * 3
    assert len(list((SUP / "split_indices").glob("*.json"))) == 144
    for (mode, seed), rows in pred.groupby(["mode", "seed"]):
        expected = subset if mode == "subset" else windows.index
        assert rows.row.is_unique and set(rows.row) == set(expected)
        assert np.array_equal(rows.truth, windows.loc[rows.row, "behavior"].eq("collect"))
        assert rows.fold.nunique() == 12
        for fold, group in rows.groupby("fold"):
            path = SUP / "split_indices" / f"{mode}_{fold}_{seed}.json"
            split = json.loads(path.read_text())
            train, val, test = (set(trial.loc[split[k]]) for k in ("tr", "va", "te"))
            assert test == {split["test"]} and set(group.row) == set(split["te"])
            assert not (train & val or test & (train | val))
        score = rows.pred.eq(rows.truth).groupby(rows.truth).mean().mean()
        assert np.isclose(score, summary.loc[(mode, seed), "ba"])
    print("PASS 144 session-disjoint fits and the original window overlap counts")


def check_supplementary():
    models = json.loads((ROOT / "configs/router_config.json").read_text())["models"]
    assert set(models) == {"assignment_head", "real_behavior_classifier", "drive_skill", "collect_skill"}
    for relative in models.values():
        path = ROOT / relative
        assert path.is_file() and path.stat().st_size > 0, path
    ref = pd.read_csv(ROOT / "evaluation/data/ablation_episode_results_r50.csv")
    for tag, n in [("compatible", 3000), ("current", 3000), ("fresh", 600)]:
        runs = results(SUP, tag + "_episodes")
        assert len(runs) == 6 * n and not runs.duplicated(["arm", "case_id"]).any()
        assert runs.groupby("case_id").episode_seed.nunique().eq(1).all()
        assert runs.episode_seed.nunique() == n
        if tag == "fresh":
            assert set(runs.episode_seed).isdisjoint(ref.episode_seed)
        for row in results(SUP, tag + "_summary").itertuples():
            group = runs[runs.arm == row.arm]
            if row.H:
                group = group[group.num_herders == row.H]
            assert len(group) == row.N and group.success.sum() == row.success
            assert np.isclose(group.steps.mean(), row.mean_steps)
        if tag == "compatible":
            for arm, label in [("full", "full"), ("legacy", "assignment_head_removed_all_visible")]:
                new = runs[runs.arm == arm].set_index("case_id").sort_index()
                old = ref[ref.variant_key == label].set_index("case_id").sort_index()
                fields = ["episode_seed", "success", "steps", "drive_steps", "collect_steps",
                          "first_mode", "switches"]
                assert len(new) == 3000 and new[fields].equals(old[fields])
    for stage in ("early", "mixed"):
        runs = results(SUP, stage + "_episodes")
        keys = ["budget", "arm", "train_seed"]
        assert len(runs) == 10800 and not runs.duplicated(keys + ["case_id"]).any()
        assert runs.groupby(keys).size().eq(300).all()
        scores = runs.groupby(["budget", "arm"]).success.mean()
        table = results(SUP, stage + "_summary").set_index(["budget", "arm"])
        assert np.allclose(scores, table.loc[scores.index, "sr"])
    print("PASS 61,200 supplementary episodes including 6,000 matches to the V2 archive")


def check_dynamic():
    for folder, n, seeds in [("", 1440, 1440), ("confirm", 960, 480), ("initial", 432, 432)]:
        prefix = folder + "_" if folder else ""
        cases = pd.read_csv(DYN / folder / "cases.csv")
        runs = results(DYN, prefix + "episodes")
        events = results(DYN, prefix + "events")
        arms = 5 if folder else 8
        assert len(cases) == n and cases.episode_seed.nunique() == seeds
        assert len(runs) == n * arms and len(events) == 4 * len(runs)
        assert runs.groupby("case_id").arm.nunique().eq(arms).all()
        assert runs.groupby("episode_seed").init_hash.nunique().eq(1).all()
        keys = ["case_id", "episode_seed", "waves", "groups"]
        assert len(runs.merge(cases[keys], on=keys, validate="m:1")) == len(runs)
        ix = ["case_id", "arm"]
        assert not events.duplicated(ix + ["wave"]).any()
        assert events.groupby(ix).size().equals(runs.set_index(ix).waves.sort_index())
        for row in results(DYN, prefix + "overall").itertuples():
            group = runs[runs.arm == row.arm]
            if folder == "confirm":
                group = group[group.groups == row.groups]
            assert len(group) == row.n and np.isclose(group.success.mean(), row.success)
            assert np.isclose(group.steps.mean(), row.steps)
    print("PASS 18,480 dynamic episodes and 73,920 scheduled events across three studies")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O so the archive checks are active.")
    check_classifier()
    check_supplementary()
    check_dynamic()
