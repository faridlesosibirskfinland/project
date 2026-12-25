"""Engineering splits on prepared arrays, with an explicit feature allowlist.

The catalogue and row selection in the supplied samples are fixed. These
per-row splits do not establish global chronology or undo sample selection.
"""
import numpy as np

SEQUENTIAL = ('R07', 'R08', 'R09', 'R12')


def history(data):
    seq, clock = data['seq'], data['clock']
    n, b = data['mask'].shape
    if (seq.ndim != 2 or seq.shape != clock.shape or seq.shape[0] != n
            or not seq.shape[1] or seq.dtype.kind not in 'iu'
            or np.any((seq < -1) | (seq >= b))):
        raise ValueError('invalid sequence shape or ID')
    valid = seq >= 0
    if np.any(valid[:, :-1] & ~valid[:, 1:]):
        raise ValueError('only left padding is supported')
    if not np.isfinite(clock[valid]).all() or np.any(
            valid[:, :-1] & (clock[:, :-1] > clock[:, 1:])):
        raise ValueError('invalid event chronology')
    return seq, clock, valid


def compact(seq, clock, keep):
    """Right align and canonicalize ties, preserving repeats."""
    s = np.full(seq.shape, -1, dtype=np.int64)
    c = np.zeros_like(clock)
    for u, mask in enumerate(keep):
        items, times = seq[u, mask], clock[u, mask]
        if len(items):
            order = np.lexsort((items, times))
            s[u, -len(items):] = items[order]
            c[u, -len(items):] = times[order]
    return s, c


def aggregate(seq, clock, keep, shape):
    s, c = compact(seq, clock, keep)
    freq = np.zeros(shape)
    last = np.zeros(shape, dtype=c.dtype)
    for j in range(s.shape[1]):
        u = np.flatnonzero(s[:, j] >= 0)
        items = s[u, j]
        freq[u, items] += 1
        last[u, items] = c[u, j]
    x = (freq > 0).astype(float)
    return dict(seq=s, clock=c, freq=freq, last=last, mask=x.copy()), x


def add_transitions(matrix, items, times):
    """One unit of mass per adjacent pair of groups, none within a tie."""
    if len(items) < 2:
        return
    if times is None or np.all(times[1:] != times[:-1]):
        np.add.at(matrix, (items[:-1], items[1:]), 1)
        return
    groups = np.split(items, np.flatnonzero(times[1:] != times[:-1])+1)
    for src, dst in zip(groups, groups[1:]):
        np.add.at(matrix, (src[:, None], dst[None, :]), 1./(len(src)*len(dst)))


def sequential(task, data):
    seq, clock, valid = history(data)
    shape = data['mask'].shape
    query = np.ones(len(seq), dtype=bool)
    if task == 'R09':
        # Reserve a fixed block of sessions, independent of click identities.
        query = np.arange(len(seq)) < min(8, len(seq)//2)
    keep = valid & (~query[:, None] | (clock < clock[:, -1:]))
    d, x = aggregate(seq, clock, keep, shape)
    if task == 'R09':
        d['train_rows'] = ~query
    if task == 'R08' and 'text' in data:
        d['text'] = data['text']
    if task == 'R12':
        d['coords'] = data['coords']
    return d, x, np.ones(shape, bool), query & keep.any(1)


def confirmed_turns(items, times, flags):
    """A message with any unflagged film cannot be a respondent turn.

    A flagged film must occur in a respondent turn. Only a unique remaining
    message can establish that turn. Never guess which repetition was a reply.
    """
    excluded = set(times[flags[items] == 0])
    confirmed = set()
    for item in np.flatnonzero(flags):
        possible = set(times[items == item]) - excluded
        if not possible:
            return []
        if len(possible) == 1:
            confirmed.update(possible)
    return sorted(confirmed)


def dialogue(data):
    """Hold out entire dialogues. Use only verified turns in training pairs."""
    s, c, valid = history(data)
    flags = data['response']
    keep = np.zeros_like(valid)
    labels = np.zeros_like(flags)
    query = np.arange(len(s)) < 8
    contexts, replies = [], []
    for u in range(len(s)):
        ids = s[u, valid[u]]
        if 'freq' in data and not np.array_equal(
                np.bincount(ids, minlength=flags.shape[1]), data['freq'][u]):
            continue  # truncated conversation
        times = c[u, valid[u]]
        turns = confirmed_turns(ids, times, flags[u])
        if not turns:
            continue
        cut = turns[0]
        keep[u] = valid[u] & (c[u] < cut)
        if query[u]:
            continue
        if keep[u].any():
            labels[u, ids[times == cut]] = 1
        for turn in turns:
            if not (times < turn).any():
                continue
            context, reply = np.zeros((2, flags.shape[1]))
            context[ids[times < turn]] = 1
            reply[ids[times == turn]] = 1
            contexts.append(context)
            replies.append(reply)
    d, x = aggregate(s, c, keep, flags.shape)
    d.update(response=labels, train_rows=~query)
    d['contexts'] = np.asarray(contexts).reshape(-1, flags.shape[1])
    d['replies'] = np.asarray(replies).reshape(-1, flags.shape[1])
    for key in ('kg', 'word_graph'):
        if key in data:
            d[key] = data[key]
    if 'item_words' in data:
        dictionary = np.asarray(data['item_words'], dtype=float)
        if dictionary.ndim != 2 or dictionary.shape[0] != x.shape[1] or not np.isfinite(dictionary).all():
            raise ValueError('invalid item words')
        d['word_context'] = x @ dictionary
    return d, x, x == 0, query & keep.any(1)


def baskets(task, data):
    orders = data['orders']
    if (orders.ndim != 3 or orders.shape[::2] != data['mask'].shape
            or orders.shape[1] < 2 or not np.isin(orders, [0, 1]).all()):
        raise ValueError('invalid basket matrix')
    observed = orders.any(2)
    if np.any(observed[:, :-1] & ~observed[:, 1:]):
        raise ValueError('noncontiguous orders')
    prior = np.zeros_like(orders, dtype=float)
    prior[:, 1:] = orders[:, :-1]
    x = prior.max(1)
    d = dict(orders=prior, mask=x.copy(), freq=prior.sum(1))
    if task == 'R10':
        return d, x, np.ones_like(x, bool), observed[:, -2]
    visible = orders[:, -1].astype(float)
    for row in visible:
        row[np.flatnonzero(row)[::2]] = 0
    d['visible'] = visible
    return d, x, visible == 0, visible.any(1)


def cold(task, data, x):
    seen = data['mask'].copy()
    if task == 'R05':
        x[:4] = seen[:4] = 0
        pool = np.broadcast_to(seen.any(0), x.shape).copy()
        d = dict(mask=seen, train_rows=np.arange(len(x)) >= 4)
        if 'U' in data:
            d['U'] = data['U']
        return d, x, pool, ~d['train_rows']
    x[:, :16] = seen[:, :16] = 0
    fit = np.arange(x.shape[1]) >= 16
    d = dict(mask=seen, train_items=fit)
    if 'V' in data:
        d['V'] = data['V']
    return d, x, np.broadcast_to(~fit, x.shape).copy(), x.any(1)


def shortlist(data, x):
    from core import original
    # MovieLens has one rating per pair. Keep the full known history before
    # the last timestamp, including low ratings in the exclusion mask.
    last = data['last']
    seen = data['mask'] > 0
    if not np.isfinite(last[seen]).all():
        raise ValueError('invalid rating timestamp')
    cutoff = np.where(seen, last, -np.inf).max(1, keepdims=True)
    seen &= last < cutoff
    x[~seen] = 0
    z = original(x)
    pool = np.zeros_like(seen)
    for u, row in enumerate(z):
        order = np.argsort(-row, kind='stable')
        pool[u, order[~seen[u, order]][:100]] = True
    return dict(mask=seen, V=data['V'], shortlist=pool), x, pool, x.any(1)
