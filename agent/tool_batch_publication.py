"""Land a concurrent tool batch's results: each durable as soon as it finishes, the transcript in call order.

In ``[A (slow), B (fast)]`` B's finished result must not wait in memory for A: a process death while A
runs would lose it, and the model would run B again. So the batch's calling (turn) thread wakes on every
completion and commits what finished at once:

* the next slot in call order is appended to ``messages`` and flushed;
* a slot that finished AHEAD of an earlier, still-running one is held out of the live transcript and
  flushed to the session DB after it. It joins ``messages`` once every earlier slot has landed, with no
  second write (its persistence marker makes the flush skip it). Every flush of the batch carries the
  held rows, so a session row deleted mid-batch is recreated with them. The live transcript, and so
  the next request, reads in call order; the stored rows are in finish order, and the
  ``order_tool_results_by_call`` repair pass puts the replayed transcript back in call order.

Every write goes through the agent's own flush, so the session's turn-lease and authority fences refuse
a stale owner's write exactly as on the in-order path. A failed write stops the batch
(``_incremental_persistence_failed``): nothing more lands and no parked worker starts. The held rows,
the unwritten one included, then join ``messages`` after the slots already there, so turn finalization
retries the unwritten row and the live transcript holds every row the store holds. A worker that
finishes after ``finish`` committed its slot, or after a failed write, is never written. Console lines
print after the batch in call order; ``tool.completed`` (with its call id) and the completion callbacks
fire as each row becomes durable, so they arrive in completion order.
"""

from __future__ import annotations

from typing import Callable


class ConcurrentBatchLanding:
    """Commit one concurrent batch's slots as they finish (``on_progress``) and close it (``finish``)."""

    def __init__(self, agent, messages: list, effective_task_id: str, batch, budget) -> None:
        self.agent, self.messages, self.effective_task_id = agent, messages, effective_task_id
        self.batch, self.budget = batch, budget
        self.next_slot = 0  # every slot below it is in ``messages``
        self.ahead: dict[int, dict] = {}  # rows waiting for an earlier slot to land
        self.console: dict[int, tuple] = {}  # slot -> (ref, duration, display result), printed by ``finish``
        self.failed = False
        self.running_label = getattr(agent, "_current_tool", None)  # the batch's "a, b" status label

    def on_progress(self) -> None:
        """Commit every finished, uncommitted slot: in call order when it is next, ahead otherwise."""
        if self.failed:
            return
        for index, outcome in enumerate(self.batch.results):
            if index < self.next_slot or index in self.ahead or outcome is None:
                continue
            if not self._commit(index, outcome):
                self._fail()
                return
        if self.running_label and self.next_slot < len(self.batch.results):
            self.agent._current_tool = self.running_label  # a commit cleared it while others still run

    def finish(self) -> bool:
        """Commit the rest in call order (synthesizing a result for any slot no worker filled) and print
        the console lines; False when a write failed (the caller must stop)."""
        for index in range(self.next_slot, len(self.batch.results)):
            if self.failed:
                break
            if index < self.next_slot:
                continue  # landed by the drain after an earlier commit
            # A worker may finish between the deadline snapshot and this loop; prefer its real result.
            if not self._commit(index, self.batch.results[index]):
                self._fail()
        self._print_console()
        return not self.failed

    def _commit(self, index: int, outcome) -> bool:
        from agent import tool_executor as te

        agent, pc = self.agent, self.batch.parsed_calls[index]
        if outcome is None:
            ref, is_error, blocked = pc.ref(self.effective_task_id), True, False
            function_result, tool_duration, effect_disposition = te._unfinished_tool_result(
                agent, ref, timed_out=index in self.batch.timed_out_indices, timeout_s=self.batch.timeout_s,
            )
        else:
            ref, function_result, tool_duration = outcome.ref, outcome.result, outcome.duration
            is_error, blocked = outcome.is_error, outcome.blocked
            effect_disposition = "none" if blocked else None
            if pc.parse_error is not None:
                ref.emit_invalid_arguments(agent, outcome.result)
        committed = te._commit_tool_result(
            agent, self.messages, ref, function_result,
            budget=self.budget, tool_duration=tool_duration, is_error=is_error, blocked=blocked,
            effect_disposition=effect_disposition, observed=outcome is not None,
            data_use=outcome.data_use if outcome else frozenset(),
            error_preview=lambda res: te._multimodal_text_summary(res)[:200],
            land=self._lander(index),
        )
        if committed is None:
            return False
        _persisted, display_result, risk_metadata = committed
        self.console[index] = (ref, tool_duration, display_result)
        te._emit_tool_complete_and_risk(agent, ref, display_result, risk_metadata, blocked)
        return True

    def _lander(self, index: int) -> Callable[[dict], bool]:
        def land(tool_message: dict) -> bool:
            from agent import tool_executor as te

            ahead = index != self.next_slot
            if ahead:
                self.ahead[index] = tool_message  # held before the write: a failed one is retried at turn end
            else:
                self.messages.append(tool_message)
            landed = te._flush_session_db_after_tool_progress(
                self.agent, self.messages, stage=f"tool result {tool_message.get('name')}{' (ahead)' if ahead else ''}",
                ahead=tuple(row for _slot, row in sorted(self.ahead.items())))
            if landed and not ahead:
                self._advance()
            return landed
        return land

    def _advance(self) -> None:
        """Move past the slot just appended, then append every durable row that was waiting on it."""
        self.next_slot += 1
        while self.next_slot in self.ahead:
            self.messages.append(self.ahead.pop(self.next_slot))
            self.next_slot += 1

    def _fail(self) -> None:
        """A write failed: land nothing more, start nothing more (parked workers never dispatch), and hand
        the held rows to the live transcript in call order, as on the in-order path a failed row stays."""
        self.failed = True
        self.batch.gate.abandon()
        self.messages.extend(row for _slot, row in sorted(self.ahead.items()))
        self.ahead.clear()

    def _print_console(self) -> None:
        from agent import tool_executor as te

        agent = self.agent
        for index in sorted(self.console):
            ref, tool_duration, display_result = self.console[index]
            if agent._should_emit_quiet_tool_messages():
                cute_msg = te._get_cute_tool_message_impl(ref.name, ref.args, tool_duration, result=display_result)
                agent._safe_print(f"  {cute_msg}")
            elif te._tool_progress_enabled(agent):
                te._print_tool_completed(agent, index + 1, tool_duration, te._multimodal_text_summary(display_result))
