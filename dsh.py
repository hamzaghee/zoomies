"""Keep the DeepSeek Harness (dsh) in step with the running llama.cpp server.

The same problem opencode.py solves, for a different client and a different
file format. dsh reads the context window out of its own settings.yaml and
never asks the server: `llm-deepseek.models[].contextWindow`, falling back to
`defaultContextWindow`, is what decides when it compacts. A number left over
from an earlier load therefore decides it wrongly, and dsh's own default is
1,000,000 - far past anything a local server serves.

Three things go out of step on a load, so three things are written:

  * `contextWindow` for the model that is up - the context it is serving is
    decided at load time, and llama.cpp can hand out less than was asked for.
  * `maxTokens` - dsh does not clamp the reply budget against the window
    (its own default is 256,000), so the window alone is not enough.
  * `agent-default-model.model` - llama.cpp serves one model at a time, so a
    selection naming anything else cannot be served at all.

settings.yaml is edited by line rather than reparsed and dumped: the comments
in it explain why each number is what it is, and a YAML round-trip would
throw them away. Only the values move; the layout around them is untouched.

The plan, the stamp, the write and the line-level YAML editing are
clientsync's, shared with opencode.py and hermes.py. What is dsh's own is
this file's shape and which three values are worth writing.
"""

import os
import re

import backends
import clientsync

from clientsync import (Plan, local_port, scalar_edit, section_span,
                        unquote, yaml_single)

CLIENT = "dsh"

# The settings section this module owns. Nothing outside it is touched,
# except the one model selection in `agent-default-model`.
_SECTION = "llm-deepseek"

# Indents in dsh's settings.yaml: a top-level section's own keys sit at two
# spaces, a model entry's keys at six. Matching the exact indent is what
# keeps a section-level `maxTokens` from being confused with a per-model one.
_KEY_INDENT = 2
_ENTRY_INDENT = 6


def config_path():
    """dsh's settings document: $DSH_HOME/settings.yaml, else ~/.dsh."""
    home = os.environ.get("DSH_HOME")
    if not home:
        home = os.path.join(os.path.expanduser("~"), ".dsh")
    return os.path.join(home, "settings.yaml")


def config_stamp(path=None):
    return clientsync.config_stamp(path or config_path())


def _model_entries(text, span):
    """[(id, entry_start, entry_end, id_line_end)] for each `- id:` entry."""
    models = re.search(r"^[ \t]+models:[ \t]*$", text[span[0]:span[1]], re.M)
    if not models:
        return []
    start = span[0] + models.end()
    heads = list(re.finditer(r"^[ \t]+-[ \t]+id:[ \t]*(.+?)[ \t]*$",
                             text[start:span[1]], re.M))
    out = []
    for i, m in enumerate(heads):
        end = start + heads[i + 1].start() if i + 1 < len(heads) else span[1]
        out.append((unquote(m.group(1)), start + m.start(), end,
                    start + m.end()))
    return out


def plan_limits(path=None, loaded=None):
    """Edits that put the running server's real context into dsh's settings.

    Only a model that is up is touched. An entry for something not loaded
    keeps whatever it has: it says nothing about a server that isn't there.
    """
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    plan = Plan(path, text, CLIENT)

    span = section_span(text, _SECTION)
    if span is None:
        plan.skipped.append("%s: no such section in %s"
                            % (_SECTION, os.path.basename(path)))
        return plan
    live = clientsync.live_by_port(loaded)
    if not live:
        return plan

    base = re.search(r"^[ \t]+baseURL:[ \t]*(\S+)[ \t]*$",
                     text[span[0]:span[1]], re.M)
    port = local_port(unquote(base.group(1))) if base else 0
    if not port:
        plan.skipped.append("%s: baseURL is not a local llama.cpp endpoint"
                            % _SECTION)
        return plan

    entries = _model_entries(text, span)
    model = next((live[(port, mid)] for mid, *_ in entries
                  if (port, mid) in live), None)

    if model is None:
        # A server is up on this port serving something the catalog does not
        # list - a freshly downloaded gguf, or an alias that changed. Said
        # rather than written: which name to file it under, and what else to
        # say about it, is a choice the full sync makes with the user
        # watching, not one to make behind a poll.
        here = [m for (p, _), m in live.items() if p == port]
        if here:
            plan.notes.append(
                "port %d is serving %r, which %s.models does not list - add it "
                "there to pick it in dsh" % (port, here[0].id, _SECTION))
        return plan

    # 1. the loaded model's own contextWindow
    for mid, entry_start, entry_end, id_line_end in entries:
        if mid != model.id:
            continue
        got = scalar_edit(plan, text, (entry_start, entry_end),
                          "contextWindow", model.context, "contextWindow",
                          _ENTRY_INDENT)
        if got is None:
            plan.edits.append((id_line_end, id_line_end, "\n%scontextWindow: %d"
                               % (" " * _ENTRY_INDENT, model.context)))
            plan.changed.append("contextWindow: unset -> %d" % model.context)
        break

    # 2. the reply budget, which dsh does not derive from the window
    want_max = backends.max_tokens_for(model.context)
    if want_max and scalar_edit(plan, text, span, "maxTokens", want_max,
                                "maxTokens", _KEY_INDENT) is None:
        plan.notes.append("%s.maxTokens is not set; dsh will fall back to its "
                          "own 256000 default" % _SECTION)

    # 3. the selection, which cannot name a model the server is not serving
    adm = section_span(text, "agent-default-model")
    if adm:
        scalar_edit(plan, text, adm, "model", yaml_single(model.id),
                    "selected model", _KEY_INDENT)
    return plan


def write(plan, backup=True):
    """Commit the plan atomically. Returns the backup path, or None."""
    return clientsync.write(plan, backup, validate=clientsync.check_yaml)
