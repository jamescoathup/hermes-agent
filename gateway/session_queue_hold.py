"""A person's Stop holds the queued input behind the turn it stopped.

Desktop's Stop pauses the queue (apps/docs/content/en/user-guide/desktop.md): the queued messages stay listed,
and none runs until the person resumes the queue, sends new input, or edits/deletes the rows. The
queue is this owner's FIFO, so the hold is too; a client that only paused its own panel showed
"paused" while the owner ran the next message.

The hold names request ids, not admission ids: an edit (``prompt.replace_queued``) admits its
replacement under the client's new submission id, which inherits the hold before it is admitted, so
the drain never claims it in between (ids are never pruned while held: an edit's id is reserved
before its row exists). Input admitted after the Stop (a background-process wake) is not held, but
waits behind the held rows in FIFO order. Cancelling a held row leaves every other row held.

The hold and the claim are one decision on the owner loop: the drain checks the head before its
preflight, and the claim's loop-side stamp checks it again, returning a row a Stop held while that
claim was in flight to the queue unstarted (``SessionAuthority._claim_next``). The release is one
decision too: new input lifts the hold in its admission's commit step, only when that write created
the row (a duplicate's receipt never does) and no ``unknown`` turn fences the FIFO, and a drain exits
on a hold only if the hold still names the head in the step it exits in, so a Resume that lands
mid-claim is never lost.

The hold is durable (``AdmissionRepository.hold_queue``): it outlives the owner, so a restart keeps
the queue paused until that Resume or new input. ``held_requests`` is this owner's view of it. The
store's own claim refuses a held head (``queue_held``) in the claim's transaction, and the replacement
of a held row inherits the hold in its admission's write, so a view an owner has not read yet (one
started after the Stop) cannot run a held row; its drain reads the stored hold before the head's
preflight, and again on that refusal. A release clears the store before the view (a Resume clears the
store, then the view), so no claim meets a stored hold the view has dropped; a Stop and an edit change
the view first, which can only hold more. ``hold_version`` counts the view's lifts and reads, so a
stored hold read before a lift is never put back.
"""
from dataclasses import asdict
from functools import partial


def next_queued(pending):
    """Mirror the transactional claim: redirects first, otherwise keep admission order."""
    return min((row for row in pending if row['status'] == 'queued'),
               key=queue_order, default=None)


def queue_order(row):
    """Active rows first, then queued corrections before ordinary messages."""
    queued = row['status'] == 'queued'
    return queued, queued and row.get('intent') != 'redirect', row.get('seq', 0)


def holds_head(live, pending, first):
    """Whether the drain must leave ``first`` (the FIFO head) queued."""
    return first is not None and first['request_id'] in live.held_requests


def queue_held(live, pending):
    """The pending snapshot's ``queue_held``: a queued row in it is held."""
    return any(row['status'] == 'queued' and row['input_id'] in live.held_requests for row in pending)


def hold(authority, ref, generation):
    """Hold every row queued now (the Stop's caller already stopped *generation*, in this same loop
    step). A row a claim committed after that generation is held too: its stamp has not run yet (it
    runs on this loop), and returns it to the queue. False when nothing was queued: an empty hold
    would only gate unrelated input admitted later. The caller stores it (``store_hold``)."""
    live = authority.sessions[ref.session_id]
    queued = {row['request_id'] for row in authority._pending_rows(ref)
              if row['status'] == 'queued' or (row['status'] == 'started' and (row['generation'] or 0) > generation)}
    if not queued:
        return False
    live.held_requests |= queued
    authority._publish_pending(ref)
    return True


async def store_hold(authority, ref):
    """Store this owner's hold, in admission order with the writes around it (a Resume after it). A
    failed write is logged: the view still holds the queue for this owner's life."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    from persistence.core.errors import STORE_FAILURES, AuthorityRefusal
    held = frozenset(authority.sessions[ref.session_id].held_requests)
    try:
        await tracked_write(authority, partial(authority_persistence(authority).admissions.hold_queue,
                                               epoch=authority.epoch, session_id=ref.session_id, request_ids=held),
                            ordered=True)
    except (AuthorityRefusal, *STORE_FAILURES):
        import logging
        logging.getLogger(__name__).warning('Session %s: the Stop\'s queue hold was not stored; a restart releases it',
                                            ref.session_id, exc_info=True)


async def restore(authority, ref, live):
    """Read the stored hold (one an earlier owner stored) into the view, unless a lift landed while it
    was read. From then on the view counts as read (``hold_version``)."""
    from gateway.session_persistence import authority_persistence
    version = live.hold_version
    held = await authority_persistence(authority).aio.admissions.queue_hold(session_id=ref.session_id)
    if live.hold_version != version:
        return
    live.hold_version += 1
    if not held <= live.held_requests:
        live.held_requests |= held
        authority._publish_pending(ref)


async def drain_holds_head(authority, ref, live, first):
    """``holds_head`` for the drain's claim. A view that has neither read nor lifted the stored hold (a
    new owner, a rebuilt ``LiveSession``) reads it first: the head's preflight (a deferred pick, the
    workspace, editor MCP, the local session's reopen write) must not run for a row the store's claim
    would refuse ``queue_held``."""
    if first is not None and not live.hold_version:
        await restore(authority, ref, live)
    return holds_head(live, None, first)


def inherit(authority, ref, old_request_id, new_request_id):
    """An edit of a held row stays held under its replacement's request id (the store's admission
    write inherits it too)."""
    live = authority.sessions.get(ref.session_id)
    if live is not None and old_request_id in live.held_requests:
        live.held_requests.add(new_request_id)


def lift(live):
    """Clear the view; the caller already cleared the store and publishes and schedules (``release``,
    or the admission of a person's new input, whose own publish and drain scheduling follow in the
    same step)."""
    live.held_requests.clear()
    live.hold_version += 1


def release(authority, ref, *, stored=False):
    """Lift the hold and let the FIFO run. A no-op (no publish) when nothing was held, in the view or
    (``stored``) the store. A drain still running (one returning a claim the hold caught) re-checks
    the hold before it exits, so the ``rescan`` this schedule leaves it claims the head
    (``SessionAuthority._claim_with_retry``)."""
    live = authority.sessions.get(ref.session_id)
    if live is None or not (live.held_requests or stored):
        return False
    lift(live)
    authority._publish_pending(ref)
    authority._schedule(ref)
    return True


async def resume_queue(connection, ref, params):
    """``prompt.resume_queue``: the person resumes the queue their Stop held. The store's hold clears
    first, then this owner's view, so no claim in between meets a hold the view no longer names. The
    view's release is the write's own follow-up: a caller cancelled mid-write (a closing socket) must not
    leave a cleared store behind a view that still holds, or an empty view that schedules nothing."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_runtime_workers import tracked_write
    authority = connection.authority
    authority.authorize(connection.actor, ref, 'session:control')
    await tracked_write(authority, partial(authority_persistence(authority).admissions.release_queue_hold,
                                           epoch=authority.epoch, session_id=ref.session_id),
                        lambda stored: release(authority, ref, stored=stored), ordered=True)
    return asdict(authority._handle(ref))
