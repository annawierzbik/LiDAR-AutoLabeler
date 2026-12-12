"""Hints in the review service (docs/adr/0041): state, counters, visibility after adding / undoing
a box, next hint, the hint actions and their event log, manual mode and LAL_HINTS_ENABLED=false."""
import pytest

from common.boxes import BoundingBox3D
from infra.points import LoaderPointSource
from infra.sessions import FileSessionStore
from tests.test_web.test_service import RESULTS, FakeLoader
from verification.session import AnnotationSession
from web.service import ReviewService


def hint(x, y, label="Car", score=0.5):
    return BoundingBox3D(x, y, -1.0, 4.0, 1.8, 1.5, 0.0, label, score)


HINTS = [[hint(20, 5)], [], [hint(20.5, 5), hint(40, -8, "Pedestrian", 0.45)]]


class Env:
    def __init__(self, tmp_path, mode="assisted"):
        self.store = FileSessionStore(tmp_path)
        self.store.create("s", AnnotationSession.from_tracking("0000", RESULTS, mode))

    def svc(self, hints=HINTS, enabled=True, message=None):
        return ReviewService(self.store.load("s"), self.store, "s", LoaderPointSource(FakeLoader()),
                             hints=hints, hints_message=message, hints_enabled=enabled)

    def events(self):
        return [e for e in self.store.events("s") if e.action.startswith("hint")]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_the_state_has_the_visible_hints_and_counters(env):
    st = env.svc().state(2)
    assert st["hints_enabled"] is True and st["hints_message"] is None
    assert [(h["id"], h["label"], h["score"]) for h in st["hints"]] == [("2:0", "Car", 0.5), ("2:1", "Pedestrian", 0.45)]
    assert st["hint_counts"] == {"frame": 2, "sequence": 3}
    assert all("hint" not in a["status"] for a in st["annotations"]) and st["stats"]["total"] == 5


def test_a_box_over_a_hint_hides_it_and_undo_brings_it_back(env):
    svc = env.svc()
    svc.session.add_manual(0, hint(20.3, 5.1))               # a box drawn over the hint
    svc._store()
    assert env.svc().state(0)["hints"] == []
    s = env.svc()
    s.act("undo", frame=0)
    assert [h["id"] for h in env.svc().state(0)["hints"]] == ["0:0"]
    s = env.svc()
    s.session.add_manual(0, hint(20.3, 5.1))
    s._store()
    st = env.svc().act("reject", frame=0, index=2)          # rejecting a human box deletes it
    assert len(st["annotations"]) == 2 and [h["id"] for h in st["hints"]] == ["0:0"]


def test_a_rejected_proposal_hides_a_hint_at_its_place(tmp_path):
    env = Env(tmp_path)
    hints = [[hint(10.2, 0.1)], [], []]                    # over the system Car of frame 0
    assert env.svc(hints).state(0)["hints"] == []          # pending proposal there
    env.svc(hints).act("reject", frame=0, index=0)
    assert env.svc(hints).state(0)["hints"] == []          # rejected: still "nothing to label here"


def test_accept_dismiss_goto_toggle_and_the_event_log(env):
    st = env.svc().act("hint_goto", frame=2, hint="2:1")
    assert st["revision"] == 0                                         # looking changes nothing
    st = env.svc().act("hint_accept", frame=2, hint="2:0")
    r = st["result"]
    assert r["frame"] == 2 and st["annotations"][r["index"]]["source"] == "hint"
    assert st["annotations"][r["index"]]["status"] == "manual" and r["joined"] is False   # 8.5 m from track 0
    assert r["track_id"] == 2 and st["annotations"][r["index"]]["track_id"] == 2
    assert [h["id"] for h in st["hints"]] == ["2:1"]                    # covered by the new box now
    st = env.svc().act("hint_dismiss", frame=2, hint="2:1")
    assert st["hints"] == [] and st["hint_counts"] == {"frame": 0, "sequence": 1}
    env.svc().act("hints_toggle", frame=2, visible=False)
    ev = env.events()
    assert [e.action for e in ev] == ["hint_goto", "hint_accept", "hint_dismiss", "hints_toggle"]
    assert ev[0].detail == {"hint": "2:1", "label_name": "Pedestrian", "score": 0.45}
    assert ev[1].detail["joined"] is False and ev[1].detail["track_id"] == 2 and ev[1].detail["hint"] == "2:0"
    assert ev[3].detail == {"visible": False}
    st = env.svc().act("undo", frame=2)
    assert [h["id"] for h in st["hints"]] == ["2:1"]
    with pytest.raises(ValueError, match="no visible hint 2:0"):     # still covered by the accepted box
        env.svc().act("hint_dismiss", frame=2, hint="2:0")


def test_next_hint(env):
    svc = env.svc()
    assert svc.next_hint(0) == {"frame": 0, "hint": "0:0"}
    assert svc.next_hint(0, "0:0") == {"frame": 2, "hint": "2:0"}
    assert svc.next_hint(2, "2:1") == {"frame": 0, "hint": "0:0"}       # wraps
    env.svc().act("hint_dismiss", frame=0, hint="0:0")
    assert env.svc().next_hint(2, "2:1") == {"frame": 2, "hint": "2:0"}


def test_no_hints_in_manual_mode_or_when_switched_off(tmp_path, env):
    manual = Env(tmp_path / "m", mode="manual")
    for st in (manual.svc().state(0), env.svc(enabled=False).state(0)):
        assert st["hints_enabled"] is False and "hints" not in st
    with pytest.raises(ValueError, match="hints are off"):
        env.svc(enabled=False).act("hint_accept", frame=0, hint="0:0")
    assert env.svc(enabled=False).next_hint(0) is None


def test_a_session_without_hints_says_why(env):
    st = env.svc(hints=None, message="hints unavailable for this session: no running GPU worker has model x").state(0)
    assert st["hints_enabled"] is True and st["hints"] == [] and st["hint_counts"] == {"frame": 0, "sequence": 0}
    assert st["hints_message"].startswith("hints unavailable")
