"""Keep Hermes in step with the running llama.cpp server.

The same problem opencode.py and dsh.py solve, for a third client. Hermes
differs from both in one way that shapes this whole module: it does not hold a
catalogue of models. It holds ONE selection - `model.default`, plus the
`fallback_providers` entries that back it up - because llama.cpp serves one
model at a time, so a fallback naming a different model would 404 rather than
help. There is nothing here to add a model to; there is only a pin to keep
current, and before this module nothing did that, so it went stale on every
swap.

Three things go out of step on a load, so three things are written:

  * `model.context_length` - Hermes pins this because with `default` blank it
    has no model id to probe and assumes 256,000 tokens, which badly overruns
    a local -c and breaks compression on long tool loops.
  * `model.default` - the id Hermes sends as the model name. Zoomies starts
    llama.cpp with `--alias <full gguf path>`, so that path verbatim is the id
    the server advertises, and anything else 404s.
  * `fallback_providers[].model` - an entry is silently DISCARDED unless both
    `provider` and `model` are non-empty (agent_init._fallback_entries), so the
    id has to be spelled out there too even though `default` is set.

config.yaml is edited by line rather than reparsed and dumped, for the reason
dsh.py gives: the comments in it explain why each number is what it is, and a
YAML round-trip would throw them away. Only the values move.

Three deliberate safety choices, because this file is dense with comments and
is not ours:

  * Nothing is ever inserted. A key that is not there is reported, not
    created - dsh.py inserts a missing `contextWindow` because it owns that
    entry, but here an absent key means Hermes falls back to its own default
    and guessing where to put a new line in someone else's commented file is
    not worth the risk.
  * Every edit is scoped to a section span. `model:` at four spaces also
    appears under the voice and reference_models sections ("model: base",
    "model: whisper-1", "model: anthropic/..."), and a loose pattern would
    happily rewrite those.
  * The result is parsed before it is committed, when PyYAML is importable.
    A write that would leave the file unloadable raises instead. That check
    is clientsync's now, so dsh gets it too - it had none of its own.

The plan, the stamp, the write and the line-level YAML editing are
clientsync's, shared with opencode.py and dsh.py. What is Hermes's own is
this file's shape and the three values above.
"""

import os
import re

import clientsync

from clientsync import (Plan, local_port, scalar_edit, section_span,
                        unquote, yaml_single)

CLIENT = "Hermes"

# Indents in Hermes's config.yaml: a top-level section's own keys sit at two
# spaces, and a fallback_providers entry's keys at four.
_KEY_INDENT = 2
_ENTRY_INDENT = 4


def config_path():
    """Hermes's config document.

    The real file is under %LOCALAPPDATA%\\hermes; the .env in that folder
    points at ~/.hermes/config.yaml, which is where it used to live, so both
    are tried and whichever exists wins.
    """
    local = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    first = os.path.join(local, "hermes", "config.yaml")
    second = os.path.join(os.path.expanduser("~"), ".hermes", "config.yaml")
    return first if os.path.isfile(first) or not os.path.isfile(second) \
        else second


def config_stamp(path=None):
    return clientsync.config_stamp(path or config_path())


def _local_provider(text):
    """(provider name, port) for the first provider pointing at a local
    llama.cpp endpoint, or (None, None).

    Hermes names its providers freely - the one here is "llama-8080" - so the
    name is read rather than assumed, and it is what the fallback entries are
    matched on below.
    """
    span = section_span(text, "providers")
    if span is None:
        return None, None
    body = text[span[0]:span[1]]
    name = None
    for line in body.splitlines():
        head = re.match(r"^ {2}([^\s#:][^:]*):[ \t]*$", line)
        if head:
            name = head.group(1).strip()
            continue
        url = re.match(r"^ {4}base_url:[ \t]*(\S+)[ \t]*$", line)
        if url and name:
            port = local_port(unquote(url.group(1)))
            if port:
                return name, port
    return None, None


def _fallback_entries(text):
    """[(provider, entry_start, entry_end)] for each fallback_providers entry."""
    span = section_span(text, "fallback_providers")
    if span is None:
        return []
    heads = list(re.finditer(r"^ {2}-[ \t]+provider:[ \t]*(.+?)[ \t]*$",
                             text[span[0]:span[1]], re.M))
    out = []
    for i, m in enumerate(heads):
        end = span[0] + heads[i + 1].start() if i + 1 < len(heads) else span[1]
        out.append((unquote(m.group(1)), span[0] + m.start(), end))
    return out


def plan_limits(path=None, loaded=None):
    """Edits that put the running server's model and context into Hermes.

    Nothing is written when no local server is up: Hermes keeping the last
    model pinned is better than Hermes pinned to nothing.
    """
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    plan = Plan(path, text, CLIENT)

    name, port = _local_provider(text)
    if not name:
        plan.skipped.append(
            "%s: no provider with a local llama.cpp base_url"
            % os.path.basename(path))
        return plan

    live = clientsync.live_by_port(loaded)
    if not live:
        return plan
    model = next((m for (p, _), m in sorted(live.items()) if p == port), None)
    if model is None:
        plan.notes.append("nothing is loaded on port %d, so the pin is left "
                          "as it is" % port)
        return plan

    # 1. the context Hermes sizes its packing against
    span = section_span(text, "model")
    if span is None:
        plan.skipped.append("no top-level `model:` section to pin")
    else:
        if scalar_edit(plan, text, span, "context_length", model.context,
                        "context_length", _KEY_INDENT) is None:
            plan.notes.append("model.context_length is not set; Hermes will "
                              "assume 256000 and overrun this server's -c")
        if scalar_edit(plan, text, span, "default", yaml_single(model.id),
                        "default model", _KEY_INDENT) is None:
            plan.notes.append("model.default is not set; Hermes will probe for "
                              "an id and can send one llama-server 404s")

    # 2. the fallback entries for this provider, which are discarded if their
    #    model is empty and 404 if it names anything else
    for provider, start, end in _fallback_entries(text):
        if provider != name:
            continue
        if scalar_edit(plan, text, (start, end), "model",
                        yaml_single(model.id), "fallback model",
                        _ENTRY_INDENT) is None:
            plan.notes.append("a fallback_providers entry for %r has no "
                              "`model:` line, so Hermes discards it" % provider)
    return plan


def write(plan, backup=True):
    """Commit the plan atomically. Returns the backup path, or None."""
    return clientsync.write(plan, backup, validate=clientsync.check_yaml)
