"""A managed worker commits a durable ``tool.dispatch`` receipt through its owner before every tool handler, and
never runs the handler, nor announces its start, when that record is not committed or a Stop or the call's own
deadline arrived first (``agent/tool_dispatch_evidence.py``).

The worker's real ``RuntimeSessionStore`` journals each record and sends it as ``worker.persist``; a fake owner RPC
answers or refuses it. Handler entry is recorded beside the RPC so the order is observed, not inferred.
"""

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.runtime_session_store import RuntimeSessionStore, WorkerPersistenceError, WorkerReceiptTimeout
from agent.runtime_session_child import ChildSessionStore
from agent.tool_dispatch_evidence import (
    DISPATCH_INTERRUPTED, DISPATCH_UNRECORDED, owner_requests_tool_dispatch, refuse_unrecorded_dispatch,
)
from tests.agent import test_run_agent as _base
from tests.agent.test_run_agent import _mock_assistant_msg, _mock_tool_call

agent = _base.agent


class _Owner:
    """The owner's ``worker.persist``: answers ``tool.dispatch`` like the receipt transaction, or refuses it."""

    def __init__(self, events, refuse=None, on_dispatch=None):
        self.events, self.refuse, self.on_dispatch, self.sent = events, refuse, on_dispatch, []

    def __call__(self, method, **params):
        assert method == 'worker.persist'
        self.sent.append(params)
        if params['operation'] != 'tool.dispatch':
            return {'value': None}
        if self.refuse is not None:
            raise WorkerPersistenceError(self.refuse)
        payload = params['payload']
        self.events.append(('dispatch', payload['tool_call_id']))
        if self.on_dispatch is not None:
            self.on_dispatch()
        return {'tool_dispatch': {'session_id': params['session_id'], 'dispatched_at': 1.0, **payload}}


def _store(tmp_path, owner, session_id, *, records=True):
    store = RuntimeSessionStore(owner, {'session_id': session_id, 'execution_id': 'exec', 'generation': 0, 'epoch': 1},
                                tmp_path / 'outbox')
    store.records_tool_dispatch = records
    return store


def _managed(agent, store, events):
    agent._session_db = store
    agent._flush_messages_to_session_db = lambda *args, **kwargs: True
    agent.tool_start_callback = lambda call_id, name, args: events.append(('start', call_id))


def _handler(events):
    def handle(name, args, task_id, **kwargs):
        events.append(('handler', args.get('q')))
        return json.dumps({'result': args.get('q')})
    return handle


def _calls(*queries):
    return [_mock_tool_call(name='web_search', arguments=json.dumps({'q': q}), call_id=f'call-{q}') for q in queries]


def test_sequential_calls_record_each_dispatch_before_its_handler(agent, tmp_path):
    events = []
    owner = _Owner(events)
    store = _store(tmp_path, owner, agent.session_id)
    _managed(agent, store, events)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a', 'b')), messages, 'task-1')
    finally:
        store.close()
    assert events == [('dispatch', 'call-a'), ('start', 'call-a'), ('handler', 'a'),
                      ('dispatch', 'call-b'), ('start', 'call-b'), ('handler', 'b')]
    assert [m['tool_call_id'] for m in messages] == ['call-a', 'call-b']
    dispatches = [p for p in owner.sent if p['operation'] == 'tool.dispatch']
    assert [p['payload'] for p in dispatches] == [
        {'tool_call_id': 'call-a', 'tool_name': 'web_search'}, {'tool_call_id': 'call-b', 'tool_name': 'web_search'}]
    assert dispatches[0]['sequence'] < dispatches[1]['sequence']
    assert all((p['execution_id'], p['generation'], p['epoch']) == ('exec', 0, 1) for p in dispatches)
    assert store.journal['pending'] == []


def test_concurrent_calls_record_each_dispatch_before_its_handler(agent, tmp_path):
    events = []
    store = _store(tmp_path, _Owner(events), agent.session_id)
    _managed(agent, store, events)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_concurrent(_mock_assistant_msg(content='', tool_calls=_calls('a', 'b', 'c')), messages, 'task-1')
    finally:
        store.close()
    for q in 'abc':
        assert events.index(('dispatch', f'call-{q}')) < events.index(('start', f'call-{q}')) < events.index(('handler', q))
    assert sorted(e for e in events if e[0] == 'handler') == [('handler', 'a'), ('handler', 'b'), ('handler', 'c')]


@pytest.mark.parametrize('reason', ['storage_unavailable', 'stale_epoch', 'stale_generation', 'permission_denied'])
def test_an_uncommitted_dispatch_record_never_runs_the_handler(agent, tmp_path, reason):
    events = []
    store = _store(tmp_path, _Owner(events, refuse=reason), agent.session_id)
    _managed(agent, store, events)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), messages, 'task-1')
        assert handler.call_count == 0
        assert events == []  # neither the record nor a start announcement
        assert DISPATCH_UNRECORDED in messages[0]['content']
        # The refusal is the store's sticky failure: no later write overtakes the unsettled entry.
        assert store.failure == reason
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def test_a_stop_during_the_record_never_runs_the_handler(agent, tmp_path):
    events = []

    def stop():
        agent._interrupt_requested = True
    store = _store(tmp_path, _Owner(events, on_dispatch=stop), agent.session_id)
    _managed(agent, store, events)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), messages, 'task-1')
    finally:
        agent._interrupt_requested = False
        store.close()
    assert handler.call_count == 0
    assert events == [('dispatch', 'call-a')]
    assert DISPATCH_INTERRUPTED in messages[0]['content'] and 'Turn interrupted' in messages[0]['content']


def test_an_uncommitted_record_in_a_concurrent_batch_runs_and_announces_nothing(agent, tmp_path):
    events = []
    store = _store(tmp_path, _Owner(events, refuse='stale_epoch'), agent.session_id)
    _managed(agent, store, events)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_concurrent(_mock_assistant_msg(content='', tool_calls=_calls('a', 'b', 'c')), messages, 'task-1')
        assert handler.call_count == 0
        assert events == []
        assert sorted(m['tool_call_id'] for m in messages) == ['call-a', 'call-b', 'call-c']
        assert all(DISPATCH_UNRECORDED in m['content'] for m in messages)
    finally:
        with pytest.raises(WorkerPersistenceError):
            store.close()


def test_a_record_acknowledged_after_the_call_deadline_never_runs_the_handler(agent, tmp_path, monkeypatch):
    import agent.tool_executor as te
    events, release, gate = [], threading.Event(), {}
    store = _store(tmp_path, _Owner(events, on_dispatch=lambda: release.wait(10)), agent.session_id)
    _managed(agent, store, events)
    monkeypatch.setattr(te, '_resolve_sequential_tool_timeout', lambda: 0.3)
    monkeypatch.setattr('agent.tool_executor_deadline.declared_deadline_floor', lambda name, args: None)
    monkeypatch.setattr('agent.tool_dispatch_helpers._extend_tool_timeout', lambda name, default: default)
    real_gate, real_worker, worker_done = te.refuse_unrecorded_dispatch, te._run_agent_tool_execution_middleware, threading.Event()
    real_abandon = te._abandoned_sequential_result

    def abandon(*args, **kwargs):
        release.set()  # the owner answers only once the executor has given up on the call
        return real_abandon(*args, **kwargs)

    def observed_gate(*args):
        gate['body'] = real_gate(*args)
        return gate['body']

    def observed_worker(*args, **kwargs):
        try:
            return real_worker(*args, **kwargs)
        finally:
            worker_done.set()
    monkeypatch.setattr(te, 'refuse_unrecorded_dispatch', observed_gate)
    monkeypatch.setattr(te, '_run_agent_tool_execution_middleware', observed_worker)
    monkeypatch.setattr(te, '_abandoned_sequential_result', abandon)
    messages = []
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)) as handler:
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), messages, 'task-1')
            assert 'timed out after 0.3s' in messages[0]['content']
            assert worker_done.wait(10)
        assert gate['body']['error'] == DISPATCH_INTERRUPTED
        assert handler.call_count == 0
        assert events == [('dispatch', 'call-a')]
    finally:
        release.set()
        store.close()


def test_without_owner_support_no_record_is_sent_and_the_handler_runs(agent, tmp_path):
    events = []
    owner = _Owner(events)
    store = _store(tmp_path, owner, agent.session_id, records=False)
    _managed(agent, store, events)
    try:
        with patch('tools.calls.handle_function_call', side_effect=_handler(events)):
            agent._execute_tool_calls_sequential(_mock_assistant_msg(content='', tool_calls=_calls('a')), [], 'task-1')
    finally:
        store.close()
    assert events == [('handler', 'a')]
    assert not [p for p in owner.sent if p['operation'] == 'tool.dispatch']


def test_a_lost_acknowledgement_resends_the_same_entry_once(tmp_path):
    events = []
    owner = _Owner(events)
    attempts = []

    def lossy(method, **params):
        attempts.append(params)
        result = owner(method, **params)
        if len(attempts) == 1:
            raise WorkerReceiptTimeout('worker_receipt_timeout')  # committed, reply lost
        return result
    store = _store(tmp_path, lossy, 's')
    try:
        record = store.record_tool_dispatch('s', 'call-1', 'terminal')
    finally:
        store.close()
    assert record['tool_call_id'] == 'call-1'
    assert [(a['sequence'], a['payload']) for a in attempts] == [(1, {'tool_call_id': 'call-1', 'tool_name': 'terminal'})] * 2
    assert store.journal == {'scope': store.scope, 'next_sequence': 2, 'pending': []}


def test_a_reserved_child_store_inherits_the_parents_dispatch_support(tmp_path):
    from agent.runtime_session_child import reserve_child_store

    def rpc(method, **params):
        if params.get('operation') == 'child.reserve':
            return {'child': {'session_id': 'child', 'execution_id': 'exec/child:1', 'generation': 0}}
        return {'value': None}
    for records in (True, False):
        parent = _store(tmp_path / str(records), rpc, 's', records=records)
        child = reserve_child_store(parent)
        try:
            assert isinstance(child, ChildSessionStore)
            assert child.records_tool_dispatch is records
        finally:
            child.close()
            parent.close()


def _ref(call_id='call-1', name='terminal'):
    return SimpleNamespace(call_id=call_id, name=name)


def _agent(store, *, interrupted=False, reason=None):
    return SimpleNamespace(_session_db=store, session_id='s', _interrupt_requested=interrupted, _tool_interrupt_reason=reason)


def test_the_gate_asks_only_a_store_that_records_dispatches():
    for store in (None, object(), MagicMock(), SimpleNamespace(records_tool_dispatch='yes')):
        assert refuse_unrecorded_dispatch(_agent(store), _ref()) is None
    mock = MagicMock()
    refuse_unrecorded_dispatch(_agent(mock), _ref())
    mock.record_tool_dispatch.assert_not_called()


def test_the_gate_refuses_before_any_record_on_stop_or_a_missing_call_id():
    store = MagicMock(records_tool_dispatch=True)
    body = refuse_unrecorded_dispatch(_agent(store, interrupted=True), _ref())
    assert body['error'] == DISPATCH_INTERRUPTED
    assert refuse_unrecorded_dispatch(_agent(store), _ref(call_id=''))['error'] == DISPATCH_UNRECORDED
    store.record_tool_dispatch.assert_not_called()


def test_a_system_abort_is_not_reported_as_a_user_stop():
    body = refuse_unrecorded_dispatch(_agent(MagicMock(records_tool_dispatch=True), interrupted=True, reason='owner_lost'), _ref())
    assert body['message'] == 'Tool was not executed. Turn aborted — owner lost'


def test_the_gate_refuses_a_call_whose_own_thread_was_interrupted():
    from tools.context import set_interrupt
    store = MagicMock(records_tool_dispatch=True)
    set_interrupt(True, threading.get_ident())
    try:
        assert refuse_unrecorded_dispatch(_agent(store), _ref())['error'] == DISPATCH_INTERRUPTED
    finally:
        set_interrupt(False, threading.get_ident())
    store.record_tool_dispatch.assert_not_called()


def test_the_gate_passes_after_a_committed_record():
    store = MagicMock(records_tool_dispatch=True)
    assert refuse_unrecorded_dispatch(_agent(store), _ref()) is None
    store.record_tool_dispatch.assert_called_once_with('s', 'call-1', 'terminal')


@pytest.mark.parametrize('request_json, expected', [
    (json.dumps({'tool_dispatch_v1': {'before_handler': True}}), True),
    (json.dumps({'tool_dispatch_v1': {'before_handler': 'true'}}), False),
    (json.dumps({'tool_dispatch_v1': True}), False),
    (json.dumps({}), False),
    (None, False),
])
def test_only_an_owner_that_asks_gets_dispatch_records(request_json, expected):
    assert owner_requests_tool_dispatch({'policy': {'request_json': request_json}}) is expected
