"""The fragment criterion (docs/adr/0042, section 3) on synthetic window rows, and the assignment
table of section 1."""
import pytest

from scripts.select_study_fragments import choose, distance, f_candidates
from scripts.setup_user_study import (
    PARTICIPANTS,
    StudyError,
    assignment_rows,
    read_assignments,
    write_assignments,
)


def row(seq, start, length=20, boxes=100, ped=20, keys=35, ratio=0.8, median=5.0, mean=None, car_tracks=5,
        ped_tracks=1):
    mean = boxes / length if mean is None else mean
    return {"seq": seq, "L": length, "start": start, "boxes": boxes, "mean_per_frame": mean, "seq_median": median,
            "car": boxes - ped, "ped": ped, "cyc": 0, "ped_share": ped / boxes, "car_tracks": car_tracks,
            "ped_tracks": ped_tracks, "tracks": car_tracks + ped_tracks, "hints_per_frame": 1.0, "v21_ratio": ratio,
            "v21_cost": keys * ratio, "manual_keys": keys}


def s_row(seq, start, mean=2.0, median=2.0, car_tracks=3):
    return row(seq, start, boxes=int(mean * 20), ped=6, keys=13, ratio=0.5, median=median, mean=mean,
               car_tracks=car_tracks)


def test_task_candidates_need_typical_windows_both_classes_and_30_to_40_keys():
    rows = [row("A", 0), row("A", 5, mean=5.6), row("A", 10, keys=41), row("A", 15, keys=29),
            row("A", 20, ped_tracks=0), row("A", 25, length=26), row("A", 30, length=19), row("A", 35, keys=30),
            row("A", 40, length=25, boxes=125, keys=40)]
    assert [(r["start"], r["L"]) for r in f_candidates(rows)] == [(0, 20), (35, 20), (40, 25)]


def test_the_pair_with_the_smallest_distance_from_two_sequences_wins():
    rows = [row("A", 0, boxes=100), row("A", 5, boxes=101),            # the closest pair, but one sequence
            row("B", 0, boxes=110, ped=20, ratio=0.85), row("C", 0, boxes=104, ped=21, ratio=0.82),
            s_row("D", 0)]
    pick = choose(rows)
    assert (pick["F1"]["seq"], pick["F2"]["seq"]) == ("A", "C")       # F1 = the lower sequence
    assert pick["D"] == pytest.approx(distance(rows[0], rows[3]), abs=1e-12) or \
        pick["D"] == pytest.approx(distance(rows[1], rows[3]), abs=1e-12)
    assert pick["S"]["seq"] == "D"
    assert pick["next_D"] >= pick["D"]


def test_ties_go_to_the_lower_sequence_then_start():
    rows = [row("B", 10), row("A", 5), row("A", 0), row("C", 0), s_row("D", 0)]
    pick = choose(rows)
    assert pick["D"] == 0.0
    assert (pick["F1"]["seq"], pick["F1"]["start"], pick["F2"]["seq"], pick["F2"]["start"]) == ("A", 0, "B", 10)


def test_training_fragment_comes_from_a_third_sequence_and_is_closest_to_its_median():
    rows = [row("A", 0), row("B", 0),
            s_row("A", 0), s_row("D", 5, mean=2.4), s_row("D", 10, mean=2.25), s_row("E", 0, mean=1.75),
            s_row("F", 0, car_tracks=2), s_row("G", 0, mean=2.6)]
    s = choose(rows)["S"]
    assert (s["seq"], s["start"]) == ("D", 10)                        # |2.25 - 2| = |1.75 - 2|: lower sequence


def test_no_candidates_is_an_error():
    with pytest.raises(ValueError, match="task fragments"):
        choose([row("A", 0), row("A", 5), s_row("D", 0)])
    with pytest.raises(ValueError, match="training fragment"):
        choose([row("A", 0), row("B", 0), s_row("A", 0)])


# ------------------------------------------------------------------ assignments
def test_assignment_table_is_the_rotation_of_the_adr(tmp_path):
    rows = assignment_rows("m")
    table = {(r["participant"], r["task"]): (r["mode"], r["fragment"], r["model"]) for r in rows}
    assert table == {
        ("U1", 1): ("manual", "F1", ""), ("U1", 2): ("assisted", "F2", "m"),
        ("U2", 1): ("assisted", "F1", "m"), ("U2", 2): ("manual", "F2", ""),
        ("U3", 1): ("manual", "F2", ""), ("U3", 2): ("assisted", "F1", "m"),
        ("U4", 1): ("assisted", "F2", "m"), ("U4", 2): ("manual", "F1", ""),
        ("U5", 1): ("manual", "F1", ""), ("U5", 2): ("assisted", "F2", "m"),
    }
    for p in PARTICIPANTS:                    # every participant: both modes, both task fragments
        mine = [r for r in rows if r["participant"] == p]
        assert {r["mode"] for r in mine} == {"manual", "assisted"} and {r["fragment"] for r in mine} == {"F1", "F2"}
    path = write_assignments(tmp_path / "a.csv", "m")
    assert read_assignments(path) == rows


def test_the_committed_assignments_are_the_generated_ones():
    assert read_assignments() == assignment_rows()


def test_a_wrong_assignment_row_is_refused(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("participant,task,mode,fragment,model\nU1,1,manual,S,\n")
    with pytest.raises(StudyError):
        read_assignments(path)


def test_the_committed_fragments_meet_the_criterion():
    from scripts.select_study_fragments import F_KEYS, F_LENGTHS, S_LENGTH, TYPICAL
    from scripts.setup_user_study import load_fragments

    f = load_fragments()
    assert sorted(f) == ["F1", "F2", "S"]
    assert len({f["S"]["sequence"], f["F1"]["sequence"], f["F2"]["sequence"]}) == 3
    for k in ("F1", "F2"):
        assert f[k]["frames"] in F_LENGTHS and F_KEYS[0] <= f[k]["manual_key_boxes"] <= F_KEYS[1]
        assert abs(f[k]["gt_per_frame"] - f[k]["sequence_median_per_frame"]) <= TYPICAL
        assert f[k]["car_tracks"] >= 1 and f[k]["pedestrian_tracks"] >= 1
    assert f["S"]["frames"] == S_LENGTH and f["S"]["car_tracks"] >= 3 and f["S"]["pedestrian_tracks"] >= 1
