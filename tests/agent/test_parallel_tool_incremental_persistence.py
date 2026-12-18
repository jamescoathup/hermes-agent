"""A concurrent tool batch makes each result durable as soon as it finishes.

``[A (blocked), B (instant)]``: B's row reaches the session DB while A still runs, so a process death
mid-A keeps B's exact result and leaves A unanswered; when A finishes, the live transcript lists
``A, B`` (call order), B is stored once, and the replayed transcript is in call order too. A write
the store refuses (a replaced turn owner, a transient failure) stops the batch before anything else
lands, and the refused row stays in the live transcript for the turn-end save.

The batch tests drive the real concurrent executor against a real SQLite store (read back through a
fresh read-only connection). Faked: ``_invoke_tool`` (the dispatch surface), ``maybe_persist_tool_result``
(no result spilling) and background titles; the transient-failure test wraps the agent's flush to refuse
one write. The ``order_tool_results_by_call`` tests call the replay pass directly.
"""

import os
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from persistence.conversation.messages import ConversationRequest
from session_rules.tool_result_order import order_tool_results_by_call
from session_rules.turns import _DB_PERSISTED_MARKER, repair_message_sequence
from tests.agent.test_session_row_under_live_agent_persist import _drop_row
from tests.agent.test_tool_call_incremental_persistence import (
    _attach_real_session_db, _disable_background_titles, _make_agent,
)
from tests.fixtures.storage_read import conversation
from tests.gateway.fixtures.storage_handles import close_storage_handles
from tests.waiting import wait_until


def _calls(*names):
    return [{"id": f"call_{n}", "type": "function", "function": {"name": "web_search", "arguments": "{}"}}
            for n in names]


def _fresh_tool_rows(home: Path, session_id: str) -> list[tuple[str, str]]:
    """Raw stored tool rows: a fresh read-only connection, id (write) order."""
    conn = sqlite3.connect(f"file:{home / 'state.db'}?mode=ro", uri=True)
    try:
        return [tuple(row) for row in conn.execute(
            "SELECT tool_call_id, content FROM messages WHERE session_id = ? AND role = 'tool' AND active = 1 "
            "ORDER BY id", (session_id,))]
    finally:
        conn.close()


def _live_tool_rows(messages) -> list[tuple[str, str]]:
    return [(m["tool_call_id"], m["content"]) for m in messages if m.get("role") == "tool"]


class _Batch:
    """Run ``calls`` concurrently on a background thread with the ``parked`` ones blocked until ``release``."""

    def __init__(self, agent, messages, *, calls, on_b=None, parked=("call_A",)):
        self.agent, self.messages, self.release = agent, messages, threading.Event()
        self.on_b, self.parked = on_b, parked
        assistant = SimpleNamespace(content="", tool_calls=[
            SimpleNamespace(id=c["id"], type="function", function=SimpleNamespace(**c["function"])) for c in calls])
        self.thread = threading.Thread(target=self._run, args=(assistant,), daemon=True)
        self.error = None
        self.invoked: list = []
        self.returned: list = []

    def _invoke(self, name, args, task_id, call_id, **_kwargs):
        self.invoked.append(call_id)
        if call_id in self.parked:
            assert self.release.wait(30), f"test never released {call_id}"
        elif call_id == "call_B" and self.on_b is not None:
            self.on_b()
        self.returned.append(call_id)
        return f"RESULT-{call_id[-1]}"

    def _run(self, assistant):
        try:
            with (patch.object(self.agent, "_invoke_tool", side_effect=self._invoke),
                  patch("agent.tool_executor.maybe_persist_tool_result", side_effect=lambda **kw: kw["content"])):
                self.agent._execute_tool_calls_concurrent(assistant, self.messages, "task-1")
        except BaseException as exc:  # surfaced by finish()
            self.error = exc

    def __enter__(self):
        self.thread.start()
        return self

    def finish(self):
        self.release.set()
        self.thread.join(30)
        assert not self.thread.is_alive()
        if self.error is not None:
            raise self.error

    def __exit__(self, *_exc):
        self.release.set()
        self.thread.join(30)


def _seeded(tmp_path, session_id, calls):
    agent = _make_agent(tmp_path / "agent-home")
    db = _attach_real_session_db(agent, tmp_path / "state.db", session_id)
    messages = [{"role": "user", "content": "search them all"},
                {"role": "assistant", "content": "", "tool_calls": [dict(c) for c in calls]}]
    assert agent._flush_messages_to_session_db(messages) is not False
    return agent, db, messages


def _replayed_tool_ids(db, session_id):
    replay = conversation(db, session_id, ConversationRequest(repair_alternation=True))
    return [m.get("tool_call_id") for m in replay if m["role"] == "tool"]


def test_fast_result_is_durable_while_the_slow_call_still_runs(tmp_path):
    calls = _calls("A", "B")
    agent, db, messages = _seeded(tmp_path, "early-b", calls)
    completed_while_a_ran: list = []
    agent.tool_complete_callback = lambda call_id, *_a: completed_while_a_ran.append(
        (call_id, _fresh_tool_rows(tmp_path, "early-b")))

    with _Batch(agent, messages, calls=calls) as batch:
        wait_until(lambda: completed_while_a_ran, what="B's completion callback")
        # A is still parked: B alone is durable and A is unanswered (a restart would not re-run B).
        assert batch.thread.is_alive()
        assert _fresh_tool_rows(tmp_path, "early-b") == [("call_B", "RESULT-B")]
        assert not any(m.get("role") == "tool" for m in messages), "B joined the live transcript ahead of A"
        # The completion projection fired only once B's row was durable.
        assert completed_while_a_ran == [("call_B", [("call_B", "RESULT-B")])]
        batch.finish()

    assert _live_tool_rows(messages) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B")]
    stored = _fresh_tool_rows(tmp_path, "early-b")
    assert stored == [("call_B", "RESULT-B"), ("call_A", "RESULT-A")]  # finish order on disk, each once
    assert _replayed_tool_ids(db, "early-b") == ["call_A", "call_B"]
    assert getattr(agent, "_incremental_persistence_failed", False) is False


def test_every_result_that_finished_ahead_joins_the_transcript_once_the_slow_call_lands(tmp_path):
    calls = _calls("A", "B", "C")
    agent, db, messages = _seeded(tmp_path, "drain", calls)

    with _Batch(agent, messages, calls=calls) as batch:
        wait_until(lambda: len(_fresh_tool_rows(tmp_path, "drain")) == 2, what="B and C durable")
        assert not any(m.get("role") == "tool" for m in messages)
        batch.finish()

    assert _live_tool_rows(messages) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B"), ("call_C", "RESULT-C")]
    stored = _fresh_tool_rows(tmp_path, "drain")
    assert sorted(stored) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B"), ("call_C", "RESULT-C")]
    assert stored[-1] == ("call_A", "RESULT-A")
    assert _replayed_tool_ids(db, "drain") == ["call_A", "call_B", "call_C"]


def test_a_session_row_lost_mid_batch_is_recreated_with_the_result_that_finished_ahead(tmp_path):
    calls = _calls("A", "B")
    agent, db, messages = _seeded(tmp_path, "healed", calls)

    with _Batch(agent, messages, calls=calls) as batch:
        wait_until(lambda: _fresh_tool_rows(tmp_path, "healed"), what="B durable")
        _drop_row(db, "healed")  # e.g. an in-place store rebuild: no retirement tombstone
        batch.finish()  # A's write finds the row gone: the recreated session replays the transcript

    assert _live_tool_rows(messages) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B")]
    assert sorted(_fresh_tool_rows(tmp_path, "healed")) == [("call_A", "RESULT-A"), ("call_B", "RESULT-B")]
    assert _replayed_tool_ids(db, "healed") == ["call_A", "call_B"]
    assert getattr(agent, "_incremental_persistence_failed", False) is False


def test_interrupt_while_the_slow_call_runs_keeps_the_fast_result(tmp_path):
    calls = _calls("A", "B")
    agent, _db, messages = _seeded(tmp_path, "interrupt-b", calls)

    with _Batch(agent, messages, calls=calls) as batch:
        wait_until(lambda: _fresh_tool_rows(tmp_path, "interrupt-b"), what="B durable")
        agent._tool_interrupt_reason = "user sent a new message"
        agent._interrupt_requested = True  # what agent.interrupt() publishes, without touching thread bits
        batch.thread.join(30)
        assert not batch.thread.is_alive()
    agent.clear_interrupt()

    tool_rows = _live_tool_rows(messages)
    assert [cid for cid, _ in tool_rows] == ["call_A", "call_B"]
    assert tool_rows[1] == ("call_B", "RESULT-B")
    assert "cancelled" in tool_rows[0][1].lower()
    stored = dict(_fresh_tool_rows(tmp_path, "interrupt-b"))
    assert stored["call_B"] == "RESULT-B" and "cancelled" in stored["call_A"].lower()
    assert len(_fresh_tool_rows(tmp_path, "interrupt-b")) == 2


def test_a_replaced_turn_owner_refuses_the_early_write_and_every_later_one(tmp_path):
    calls = _calls("A", "B")
    agent, db, messages = _seeded(tmp_path, "stale-owner", calls)
    old, new = f"pid={os.getpid()}:turn=old", f"pid={os.getpid()}:turn=new"  # live holders: never reclaimed as dead
    assert db.coordination.try_acquire_turn_lease(session_id="stale-owner", holder=old)
    agent._active_session_turn_lease_holder = old

    def _takeover():  # a newer owner claims the conversation before B's result is written
        db.coordination.release_turn_lease(session_id="stale-owner", holder=old)
        assert db.coordination.try_acquire_turn_lease(session_id="stale-owner", holder=new)

    agent.tool_complete_callback = MagicMock()
    with _Batch(agent, messages, calls=calls, on_b=_takeover) as batch:
        wait_until(lambda: getattr(agent, "_incremental_persistence_failed", False), what="the refused write")
        assert agent._last_persistence_error_cause == "turn_lease"
        batch.finish()

    assert _fresh_tool_rows(tmp_path, "stale-owner") == []
    # A's write never ran; B's refused row stays live and unwritten, as a refused in-order row does.
    assert _live_tool_rows(messages) == [("call_B", "RESULT-B")]
    assert not messages[-1].get(_DB_PERSISTED_MARKER)
    agent.tool_complete_callback.assert_not_called()


def test_a_commit_that_raises_while_calls_run_starts_no_queued_call(tmp_path, monkeypatch):
    calls = _calls("A", "B", "C", "D")
    agent, _db, messages = _seeded(tmp_path, "raising-commit", calls)
    # Two workers: A and B start, C takes B's worker once B returns, and D waits for a free one.
    monkeypatch.setattr("agent.tool_executor._MAX_TOOL_WORKERS", 2)

    with (patch.object(agent, "_tool_result_content_for_active_model", side_effect=RuntimeError("commit failed")),
          _Batch(agent, messages, calls=calls, parked=("call_A", "call_C")) as batch):
        batch.thread.join(10)  # B's commit raised while A and C still run
        assert not batch.thread.is_alive(), "the raising batch waited for its running workers"
        assert isinstance(batch.error, RuntimeError)
        batch.release.set()
        # C took B's freed worker, unless the raise came first and cancelled it with D.
        wait_until(lambda: set(batch.invoked) & {"call_A", "call_C"} <= set(batch.returned), what="the running calls returned")

    assert "call_D" not in batch.invoked


@pytest.mark.parametrize("refused", ["call_B", "call_A"], ids=["ahead-write", "in-order-write-after-an-ahead-one"])
def test_a_transiently_refused_write_is_saved_once_by_the_turn_end_save(tmp_path, refused):
    calls = _calls("A", "B")
    agent, _db, messages = _seeded(tmp_path, "transient", calls)
    real_flush = agent._flush_messages_to_session_db
    refusals: list = []

    def _flush(batch_messages, conversation_history=None):
        if not refusals and any(m.get("tool_call_id") == refused and not m.get(_DB_PERSISTED_MARKER)
                                for m in batch_messages):
            refusals.append(refused)
            return False
        return real_flush(batch_messages, conversation_history)

    agent._flush_messages_to_session_db = _flush
    agent.tool_complete_callback = MagicMock()
    with _Batch(agent, messages, calls=calls) as batch:
        # B's write comes first either way: refused, or durable ahead of A's refused one.
        wait_until(lambda: refusals or _fresh_tool_rows(tmp_path, "transient"), what="B's write")
        batch.finish()

    assert refusals == [refused] and agent._incremental_persistence_failed is True
    # Every row the batch produced is live in call order, so the turn-end save can retry the refused one.
    assert _live_tool_rows(messages) == (
        [("call_B", "RESULT-B")] if refused == "call_B" else [("call_A", "RESULT-A"), ("call_B", "RESULT-B")])
    assert agent._persist_session(messages) is True
    stored = _fresh_tool_rows(tmp_path, "transient")
    assert sorted(stored) == sorted(_live_tool_rows(messages))  # the refused row exactly once
    assert agent.tool_complete_callback.call_count == (0 if refused == "call_B" else 1)


def _tool(call_id, content="r"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _assistant(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "t", "arguments": "{}"}} for i in ids]}


def test_replay_pass_restores_call_order_of_a_finish_order_run():
    stored = [{"role": "user", "content": "go"}, _assistant("a", "b", "c"), _tool("c"), _tool("a"), _tool("b"),
              {"role": "assistant", "content": "done"}]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 1
    assert [m.get("tool_call_id") for m in ordered] == [None, None, "a", "b", "c", None]
    assert [m.get("tool_call_id") for m in stored][2:5] == ["c", "a", "b"]  # input list untouched

    live = list(stored)
    assert repair_message_sequence(None, live) == 1
    assert [m.get("tool_call_id") for m in live][2:5] == ["a", "b", "c"]


@pytest.mark.parametrize("run", [
    [_tool("a"), _tool("b")],                  # already in call order
    [_tool("b"), _tool("zzz")],               # a result that pairs with no call
    [_tool("b"), _tool("b")],                 # the same call answered twice
    [_tool("b")],                             # a single result
])
def test_replay_pass_leaves_ordered_or_ambiguous_runs_as_stored(run):
    stored = [_assistant("a", "b"), *run]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 0 and ordered is stored


def test_replay_pass_orders_a_run_keyed_on_composite_ids():
    """Responses bridges may key a result on ``call_id|response_item_id``: alias pairing still orders it."""
    stored = [_assistant("a", "b"), _tool("b|item-b"), _tool("a|item-a")]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 1
    assert [m["tool_call_id"] for m in ordered[1:]] == ["a|item-a", "b|item-b"]


def test_replay_pass_never_moves_results_across_a_user_row():
    stored = [_assistant("a", "b"), _tool("b"), {"role": "user", "content": "steer"}, _tool("a")]
    ordered, repairs = order_tool_results_by_call(stored)
    assert repairs == 0 and ordered is stored
