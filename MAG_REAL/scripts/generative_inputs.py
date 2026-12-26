"""Causal input boundary. This module never returns predicted scores."""

import re
from itertools import groupby


def next_items(records):
    histories = {}
    for ts, events in groupby(sorted(records, key=lambda e: e[2]), key=lambda e: e[2]):
        pending = {}
        for u, i, _ in events:
            pending.setdefault(u, set()).add(i)
        for u, items in pending.items():
            prev = histories.setdefault(u, [])
            if prev:
                yield tuple(prev), tuple(sorted(items))
            prev.append(tuple(sorted(items)))


def prompt(history):
    return "Predict the next item from these interactions: " + " | ".join(
        ", ".join(b) for b in history
    )


def semantic_prefix(history, codes):
    # Missing codes must never trigger fitting the tokenizer on the held-out item.
    return tuple(tuple(tuple(codes[i]) for i in bucket) for bucket in history)


def dialogue_prefixes(messages, responder):
    past = []
    seen = set()
    for msg in messages:
        reply = msg["senderWorkerId"] == responder
        ids = set(re.findall(r"@(\d+)\b", msg["text"]))
        if reply and past and ids - seen:
            yield tuple(past), tuple(sorted(ids - seen))
        seen.update(ids)
        past.append((reply, msg["text"]))
