"""Contract cases for the session queue hold (``hold_queue``, ``release_queue_hold``, ``queue_hold`` and the hold's
effect on ``admit`` and ``claim``): a person's Stop keeps the FIFO paused across owner restarts, edits and cancels,
until a Resume or a person's new input."""

from __future__ import annotations

import pytest

from persistence import AuthorityRefusal, FenceStale
from persistence.authority.admissions import QueuedReplacement
from persistence.conversation.sessions import NewSession

SESSION = "sess-hold"
PRINCIPAL = "principal-hold"


def _seed(store) -> int:
    store.sessions.create(NewSession(session_id=SESSION, source="contract"))
    return store.runtime.begin_epoch(instance_id="instance-hold")


def _admit(store, epoch: int, request_id: str, **extras):
    record, created = store.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=SESSION,
                                             request_id=request_id, payload={"text": request_id}, **extras)
    assert created
    return record


def _refused_claim(store, epoch: int, **kwargs) -> str:
    with pytest.raises(AuthorityRefusal) as refused:
        store.admissions.claim(epoch=epoch, session_id=SESSION, **kwargs)
    return refused.value.reason


def test_a_held_head_refuses_the_claim_and_claims_nothing(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    first = _admit(store, epoch, "r1")
    later = _admit(store, epoch, "r2")
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset()
    assert store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1"]) == frozenset({"r1"})
    # CONTRACT: a held head refuses ``queue_held``; nothing starts and the generation does not move, and input
    # queued behind it waits in FIFO order (it is not held, but the head is).
    for head in ({}, {"head": first.admission_id}):
        assert _refused_claim(store, epoch, **head) == "queue_held"
    assert [r.status for r in store.admissions.list(session_id=SESSION)] == ["queued", "queued"]
    assert store.sessions.get(SESSION).runtime_generation == 0
    # CONTRACT: a held batch sibling refuses too.
    store.admissions.release_queue_hold(epoch=epoch, session_id=SESSION)
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r2"])
    assert _refused_claim(store, epoch, head=first.admission_id, batch=(later.admission_id,)) == "queue_held"
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION, head=first.admission_id)
    assert claimed and claimed.admission_id == first.admission_id


def test_the_hold_outlives_the_owner_until_release(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    _admit(store, epoch, "r1")
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1"])
    for name in ("restart-1", "restart-2"):
        reopened = backend.open(scope_a)
        rotated = reopened.runtime.begin_epoch(instance_id=name)
        reopened.admissions.recover(epoch=rotated)
        # CONTRACT: a later owner's claim still refuses the head the Stop held.
        assert reopened.admissions.queue_hold(session_id=SESSION) == frozenset({"r1"})
        assert _refused_claim(reopened, rotated) == "queue_held"
    # CONTRACT: the hold writes are epoch fenced; the current owner's release clears it once.
    with pytest.raises(FenceStale):
        reopened.admissions.release_queue_hold(epoch=epoch, session_id=SESSION)
    assert reopened.admissions.release_queue_hold(epoch=rotated, session_id=SESSION) is True
    assert reopened.admissions.release_queue_hold(epoch=rotated, session_id=SESSION) is False
    claimed = reopened.admissions.claim(epoch=rotated, session_id=SESSION)
    assert claimed and claimed.request_id == "r1"


def test_hold_queue_checks_ids_epoch_and_session(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    with pytest.raises(AuthorityRefusal, match="^invalid_params$"):
        store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=[""])
    with pytest.raises(FenceStale):
        store.admissions.hold_queue(epoch=epoch + 1, session_id=SESSION, request_ids=["r1"])
    with pytest.raises(AuthorityRefusal, match="^not_found$"):
        store.admissions.hold_queue(epoch=epoch, session_id="sess-absent", request_ids=["r1"])
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset()
    # CONTRACT: the hold only grows until it is released.
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1"])
    assert store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r2"]) == frozenset({"r1", "r2"})


def test_an_edit_of_a_held_row_stays_held_and_a_cancel_keeps_the_rest_held(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    edited, cancelled, other = (_admit(store, epoch, rid) for rid in ("r1", "r2", "r3"))
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1", "r2", "r3"])
    # CONTRACT: the replacement of a held row is held in the replacement's own admission write.
    _admit(store, epoch, "r1-edited", replaces=QueuedReplacement(edited.admission_id))
    assert "r1-edited" in store.admissions.queue_hold(session_id=SESSION)
    # CONTRACT: cancelling one held row leaves the others held.
    store.admissions.cancel(epoch=epoch, admission_id=cancelled.admission_id)
    assert _refused_claim(store, epoch) == "queue_held"
    assert [r.request_id for r in store.admissions.list(session_id=SESSION)] == ["r3", "r1-edited"]
    store.admissions.cancel(epoch=epoch, admission_id=other.admission_id)
    assert _refused_claim(store, epoch) == "queue_held"  # the edit is the head now, and held
    # CONTRACT: the replacement of a row nobody held is not held.
    unheld = _admit(store, epoch, "r4")
    _admit(store, epoch, "r4-edited", replaces=QueuedReplacement(unheld.admission_id))
    assert "r4-edited" not in store.admissions.queue_hold(session_id=SESSION)


def test_new_input_releases_the_hold_only_when_it_creates_the_row(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    _admit(store, epoch, "r1")
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["r1"])
    # CONTRACT: an exact replay with ``resumes_hold`` is no new input: the hold stays.
    _replay, created = store.admissions.admit(epoch=epoch, principal_id=PRINCIPAL, session_id=SESSION, request_id="r1",
                                              payload={"text": "r1"}, resumes_hold=True)
    assert not created and store.admissions.queue_hold(session_id=SESSION) == frozenset({"r1"})
    # CONTRACT: input admitted without ``resumes_hold`` (an automation row) leaves the hold.
    _admit(store, epoch, "automation")
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset({"r1"})
    _admit(store, epoch, "fresh", resumes_hold=True)
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset()
    claimed = store.admissions.claim(epoch=epoch, session_id=SESSION)
    assert claimed and claimed.request_id == "r1"


def test_new_input_behind_an_unknown_turn_keeps_the_hold(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    _admit(store, epoch, "lost")
    store.admissions.claim(epoch=epoch, session_id=SESSION)
    _admit(store, epoch, "held")
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["held"])
    rotated = store.runtime.begin_epoch(instance_id="next")
    assert store.admissions.recover(epoch=rotated) == 1
    # CONTRACT: while an ``unknown`` turn fences the FIFO, a person's new input does not release the hold.
    _admit(store, rotated, "fresh", resumes_hold=True)
    assert store.admissions.queue_hold(session_id=SESSION) == frozenset({"held"})
    lost = next(r for r in store.admissions.list(session_id=SESSION) if r.status == "unknown")
    store.admissions.resolve_unknown(epoch=rotated, admission_id=lost.admission_id, generation=lost.generation)
    assert _refused_claim(store, rotated) == "queue_held"


def test_a_rehomed_held_row_stays_held_on_its_new_session(backend, scope_a):
    store = backend.open(scope_a)
    epoch = _seed(store)
    store.sessions.create(NewSession(session_id="sess-hold-new", source="contract"))
    _admit(store, epoch, "held")
    _admit(store, epoch, "free")
    store.admissions.hold_queue(epoch=epoch, session_id=SESSION, request_ids=["held"])
    moved = store.admissions.rehome_queued(epoch=epoch, old_session_id=SESSION, new_session_id="sess-hold-new",
                                           principal_prefix="principal-")
    assert len(moved) == 2
    # CONTRACT: the move carries the hold in its own write, so the new session's claim refuses the held head.
    assert store.admissions.queue_hold(session_id="sess-hold-new") == frozenset({"held"})
    with pytest.raises(AuthorityRefusal, match="^queue_held$"):
        store.admissions.claim(epoch=epoch, session_id="sess-hold-new")
    assert store.admissions.release_queue_hold(epoch=epoch, session_id="sess-hold-new") is True
    claimed = store.admissions.claim(epoch=epoch, session_id="sess-hold-new")
    assert claimed and claimed.request_id == "held"
