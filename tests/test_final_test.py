"""T3-13: the test set is used once; paired comparison, choice and excerpts."""

import pandas as pd
import pytest

from task3_uvr.final_test import (
    choose_small_net,
    excerpt_clips,
    is_measured,
    paired,
    source_of,
    table_models,
)

CLIPS = ["a", "b", "c"]


def rows(model="M", dataset="musdb7", split="test", clips=CLIPS):
    return pd.DataFrame(
        [
            {"dataset": dataset, "model": model, "split": split, "clip": c, "stem": s, "sdr_db": 1.0}
            for c in clips
            for s in ("vocals", "accompaniment")
        ]
    )


def test_a_measured_pair_is_not_measured_again():
    assert is_measured(rows(), "musdb7", "M", "test", CLIPS)
    assert not is_measured(rows(), "musdb7_phone", "M", "test", CLIPS)
    assert not is_measured(rows(), "musdb7", "M", "validation", CLIPS)
    assert not is_measured(rows(), "musdb7", "Other", "test", CLIPS)


@pytest.mark.parametrize(
    "frame",
    [
        rows(clips=["a", "b"]),  # a clip missing, e.g. after a crash
        pd.concat([rows(), rows(clips=["a"])]),  # a clip twice
    ],
)
def test_a_partial_or_duplicated_pair_stops(frame):
    with pytest.raises(ValueError, match="expected one per clip"):
        is_measured(frame, "musdb7", "M", "test", CLIPS)


def test_paired_counts_clip_by_clip_changes():
    result = paired({"a": 2.0, "b": 0.0, "c": 5.0}, {"a": 1.0, "b": 1.0, "c": 1.0})
    assert result == {
        "median_difference_db": 1.0,
        "mean_difference_db": pytest.approx(4 / 3),
        "n_improved": 2,
        "n_clips": 3,
    }
    with pytest.raises(ValueError, match="same clips"):
        paired({"a": 1.0}, {"b": 1.0})


def test_the_higher_median_wins_when_the_paired_comparison_agrees():
    choice = choose_small_net({"clean": {"a": 1.0, "b": 2.0, "c": 3.0}, "phone": {"a": 2.0, "b": 3.0, "c": 4.0}})
    assert choice["chosen"] == "phone"
    assert choice["other"] == "clean"
    assert choice["paired_chosen_minus_other"]["n_improved"] == 3


def test_the_choice_stops_if_median_and_paired_comparison_disagree():
    # Higher median for "x", but "y" is better on most clips.
    with pytest.raises(ValueError, match="disagree"):
        choose_small_net({"x": {"a": 0.0, "b": 5.0, "c": 5.0}, "y": {"a": 1.0, "b": 5.1, "c": 4.0}})


def test_excerpt_clips_are_the_first_in_sorted_order():
    names = ["Zeno - Signs", "Al James - Schoolboy Facination", "AM Contra - Heart Peripheral", "Arise - Run"]
    assert excerpt_clips(names, 2) == ["AM Contra - Heart Peripheral", "Al James - Schoolboy Facination"]


def test_each_test_number_has_its_source_ticket():
    assert source_of("HQ 3", "musdb7") == "T3-04"
    assert source_of("mixture (reference)", "musdb7_narrowband") == "T3-07"
    assert source_of("benchmark", "musdb7_phone") == "T3-07"
    assert source_of("small network", "musdb7_phone") == "T3-08"
    assert source_of("small network", "musdb7_narrowband") == "T3-13"
    assert source_of("fine-tuned HQ 3 (C)", "musdb7") == "T3-13"


def test_each_dataset_uses_its_own_small_network():
    assert table_models("musdb7", "N")["small network"] == "SmallMaskNet_musdb7_noremix"
    assert table_models("musdb7_phone", "N")["small network"] == "SmallMaskNet_musdb7_phone_noremix"
    assert table_models("musdb7_narrowband", "N")["small network"] == "N"
