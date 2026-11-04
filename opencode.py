r"""
Zoomies - keep opencode's reasoning dropdown in step with the models.

opencode builds a model's reasoning dropdown from two places: levels it
guesses from the model's name, and the "variants" in opencode.jsonc. Its
guesses do not fit llama.cpp models. Any name containing "qwen" gets none, so
Qwen3.8's effort levels never appear, and everything else gets low / medium /
high sent as reasoning_effort, which the Ornith, Gemma and Nemotron templates
never read.

So this writes, for each model the config already lists on a Zoomies port:

    "reasoning": true/false        whether the model can reason at all
    "variants": {                  one per level its chat template accepts,
      "off": {"chat_template_kwargs": {"enable_thinking": false}},  ...
      "medium": {"disabled": true} opencode's guesses that do nothing
    }
    "options": {                   the sampling numbers from the model's
      "temperature": 0.15, ...     preset - and only those
    }

The options block matters because opencode sends it with every request,
and a request's own value beats whatever the server was started with: a
number left there quietly overrules Zoomies, which is the one place these
are meant to be set. So where a preset has a number it is written here,
and where it has none the setting is removed and the server's own value
stands. Settings Zoomies does not own - a timeout, a header - are left
alone, as are names, limits and comments. An agent's "variant" is only
touched when it names a variant this replaced, and then only if a new
level sends the same kwargs.

Levels are listed least reasoning first on purpose: opencode runs titles and
summaries with a model's first variant.

Writing the number is not the same as the number being used, because
opencode's config is not the only thing opencode reads. audit() says where a
value written here loses to something further down - another config file, an
agent, a variant, a name opencode recognises - and it runs with every full
sync, because a setting that is quietly ignored looks exactly like one that
is quietly wrong.
"""

import json
import os
import re

import backends
import clientsync
import optimizer
import reasoning
import state

from clientsync import Plan, local_port

# opencode's own guesses (transform.ts, variants()): no levels for these
# names, low / medium / high for any other reasoning model on
# @ai-sdk/openai-compatible.
OPENCODE_NO_GUESS = ("deepseek-chat", "deepseek-reasoner", "deepseek-r1",
                     "deepseek-v3", "minimax", "glm", "kimi", "k2p", "qwen",
                     "big-pickle")
OPENCODE_GUESSES = ("low", "medium", "high")

CLIENT = "opencode"

# Where opencode looks, in the order it merges them: later wins. The global
# folder's three files are all read, so the one Zoomies writes has to be the
# last of them that exists, and OPENCODE_CONFIG - which opencode merges after
# the lot - has to be written instead when it is set. What this list cannot
# cover is a project's own opencode.json, which opencode merges after
# everything here; audit() says so rather than pretending otherwise.
GLOBAL_FILES = ("config.json", "opencode.json", "opencode.jsonc")


def config_folder():
    return os.path.join(os.path.expanduser("~"), ".config", "opencode")


def config_path():
    """The file to write: the last one opencode reads that we can own.

    OPENCODE_CONFIG first, because opencode merges it after the global
    folder and a value there would beat anything written in the folder.
    Otherwise the global folder, last file first: opencode merges
    config.json, then opencode.json, then opencode.jsonc, so writing an
    earlier one while a later one exists would write a value that loses.
    """
    override = os.environ.get("OPENCODE_CONFIG")
    if override:
        return override
    folder = config_folder()
    for name in reversed(GLOBAL_FILES):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            return path
    return os.path.join(folder, "opencode.jsonc")


def config_stamp(path=None):
    return clientsync.config_stamp(path or config_path())


# --------------------------------------------------------------------------
# JSONC with positions - enough to change a value without touching the
# comments and layout around it
# --------------------------------------------------------------------------

class Node:
    def __init__(self, start):
        self.start, self.end = start, start
        self.value = None
        self.members = []       # objects: (key, value Node, key start)

    def get(self, key):
        return next((n for k, n, _ in self.members if k == key), None)


class _Parser:
    def __init__(self, text):
        self.t, self.i = text, 0

    def fail(self, what):
        line = self.t.count("\n", 0, self.i) + 1
        raise ValueError("%s at line %d" % (what, line))

    def skip(self):
        t = self.t
        while self.i < len(t):
            c = t[self.i]
            if c in " \t\r\n\ufeff":
                self.i += 1
            elif t.startswith("//", self.i):
                nl = t.find("\n", self.i)
                self.i = len(t) if nl < 0 else nl + 1
            elif t.startswith("/*", self.i):
                close = t.find("*/", self.i + 2)
                if close < 0:
                    self.fail("unclosed comment")
                self.i = close + 2
            else:
                return

    def value(self):
        self.skip()
        node, t = Node(self.i), self.t
        if self.i >= len(t):
            self.fail("unexpected end")
        c = t[self.i]
        if c == "{":
            self.i += 1
            node.value = {}
            while True:
                self.skip()
                if t.startswith("}", self.i):
                    self.i += 1
                    break
                key_start = self.i
                key = self.string()
                self.skip()
                if not t.startswith(":", self.i):
                    self.fail("expected ':'")
                self.i += 1
                child = self.value()
                node.members.append((key, child, key_start))
                node.value[key] = child.value
                self.skip()
                if t.startswith(",", self.i):
                    self.i += 1
                elif not t.startswith("}", self.i):
                    self.fail("expected ',' or '}'")
        elif c == "[":
            self.i += 1
            node.value = []
            while True:
                self.skip()
                if t.startswith("]", self.i):
                    self.i += 1
                    break
                node.value.append(self.value().value)
                self.skip()
                if t.startswith(",", self.i):
                    self.i += 1
                elif not t.startswith("]", self.i):
                    self.fail("expected ',' or ']'")
        elif c == '"':
            node.value = self.string()
        else:
            m = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null"
                           ).match(t, self.i)
            if not m:
                self.fail("unexpected %r" % c)
            node.value = json.loads(m.group(0))
            self.i = m.end()
        node.end = self.i
        return node

    def string(self):
        m = re.compile(r'"(?:[^"\\]|\\.)*"', re.S).match(self.t, self.i)
        if not m:
            self.fail("expected a string")
        self.i = m.end()
        return json.loads(m.group(0))


def parse(text):
    p = _Parser(text)
    root = p.value()
    p.skip()
    if p.i != len(text):
        p.fail("trailing text")
    return root


def _indent_at(text, pos):
    line_start = text.rfind("\n", 0, pos) + 1
    return re.match(r"[ \t]*", text[line_start:]).group(0)


def _render(value, indent):
    return json.dumps(value, indent=2).replace("\n", "\n" + indent)


# --------------------------------------------------------------------------
# working out the changes
# --------------------------------------------------------------------------

def variants_for(model_id, spec):
    """The variants block opencode should have for this model."""
    out = {level: {"chat_template_kwargs": spec.kwargs[level]}
           for level in spec.levels}
    lowered = model_id.lower()
    if spec.thinks and not any(s in lowered for s in OPENCODE_NO_GUESS):
        # Where a guess shares a level's name (Muse Glimmer's low / medium /
        # high) opencode merges the two and also sends reasoning_effort with
        # the same value - which llama.cpp hands the template as
        # reasoning_strength too, so it agrees with the kwargs.
        for guess in OPENCODE_GUESSES:
            out.setdefault(guess, {"disabled": True})
    return out


# What opencode sends per request, and what Zoomies calls the same setting.
# Anything else in an "options" block - a timeout, a header - is none of our
# business and is left exactly as written.
SAMPLING_OPTIONS = {
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "repeat_penalty": "repeat_penalty",
    "presence_penalty": "presence_penalty",
    "seed": "seed",
}
# The same settings under the names the ai-sdk spells them, so a block
# written by hand in camelCase is recognised rather than duplicated.
_OPTION_ALIASES = {"topP": "top_p", "topK": "top_k", "minP": "min_p",
                   "repeatPenalty": "repeat_penalty",
                   "repetition_penalty": "repeat_penalty",
                   "presencePenalty": "presence_penalty"}


def _sampling_for_config(model):
    """The sampling numbers Zoomies owns for this model, or (None, why).

    They come from the model's presets, which is the only place Zoomies
    keeps numbers when the GUI is not open. Presets that disagree are the
    one case left alone: there is no single answer to write.

    A preset with no sampling numbers still counts as an answer - opencode
    is stripped back to the server's own values - because a model whose
    numbers live in two places is exactly what this is meant to end. The
    summary says so per model, loudly enough to act on: the fix is to save
    the numbers into the preset, not to leave them in opencode.
    """
    presets = list(state.presets_for(
        [c for c in (model.id, model.gguf_path, model.label) if c], "llamacpp"))
    subsets = []
    for preset in presets:
        settings = preset.get("settings") or {}
        # As numbers, because that is what opencode sends and what the
        # preset means - a quoted "40" reached llama.cpp as a string and was
        # ignored. to_number returns None for anything that is not a number,
        # and those are dropped rather than written: a null in the options
        # block is not a setting, it is a setting that cannot be read.
        numbers = {k: optimizer.to_number(settings[k], k)
                   for k in SAMPLING_OPTIONS
                   if settings.get(k) not in (None, "")}
        subsets.append({k: v for k, v in numbers.items() if v is not None})
    for other in subsets[1:]:
        if other != subsets[0]:
            return None, ("its presets disagree about the sampling numbers "
                          "(%s vs %s)." % (subsets[0] or "none", other or "none"))
    return (subsets[0] if subsets else {}), ""


def _plan_options(plan, name, mnode, anchor, indent, wanted):
    """Make opencode's options block say what Zoomies says, and nothing else.

    opencode sends these with every request, and a request's own value beats
    whatever the server was started with - so a number left here quietly
    overrules Zoomies. Where Zoomies has a number, it is written; where it
    has none, the setting is removed and the server's own value stands.

    wanted is None when Zoomies cannot say what the numbers should be; then
    the block is not touched at all.
    """
    if wanted is None:
        return []
    o_node = mnode.get("options")
    old = dict((o_node.value if o_node else None) or {})
    keep = {k: v for k, v in old.items()
            if _OPTION_ALIASES.get(k, k) not in SAMPLING_OPTIONS}
    had = {_OPTION_ALIASES.get(k, k): v for k, v in old.items()
           if _OPTION_ALIASES.get(k, k) in SAMPLING_OPTIONS}
    new_options = dict(keep)
    new_options.update({SAMPLING_OPTIONS[k]: v for k, v in wanted.items()})
    if new_options == old:
        return []

    if not new_options:
        _remove_member(plan, mnode, "options")
    elif o_node is not None:
        plan.edits.append((o_node.start, o_node.end,
                           _render(new_options, indent)))
    else:
        plan.edits.append((anchor.end, anchor.end, ',\n%s"options": %s'
                           % (indent, _render(new_options, indent))))

    what = []
    for key in SAMPLING_OPTIONS:
        before, after = had.get(key), wanted.get(key)
        if before == after:
            continue
        if after is None:
            what.append("%s %s removed" % (key, json.dumps(before)))
        elif before is None:
            what.append("%s %s" % (key, json.dumps(after)))
        else:
            what.append("%s %s -> %s" % (key, json.dumps(before),
                                         json.dumps(after)))
    return ["options: " + ", ".join(what)] if what else []


_QUOTED_NUMBER = re.compile(r"\s*-?\d+(?:\.\d+)?\s*")


def _unquote_sampling(plan, mnode):
    """Turn sampling numbers written as strings back into numbers.

    llama.cpp reads the request body with nlohmann::json, which will not take
    "20" where it wants 20: the whole request is refused with "Field 'top_k':
    type must be number, but is string". Only the type changes - the number
    is the one already written - so this needs no preset, and is as safe for
    an entry that is down as for one that is up. The variants are checked as
    well as the options block, because opencode merges a variant over it and
    sends the result.
    """
    blocks = [("", mnode.get("options"))]
    v_node = mnode.get("variants")
    blocks += [("variant %s " % k, n)
               for k, n, _ in (v_node.members if v_node else [])]
    what = []
    for where, block in blocks:
        for key, node, _ in (block.members if block else []):
            canon = _OPTION_ALIASES.get(key, key)
            if canon not in SAMPLING_OPTIONS or not isinstance(node.value, str) \
                    or not _QUOTED_NUMBER.fullmatch(node.value):
                continue
            number = optimizer.to_number(node.value.strip(), canon)
            plan.edits.append((node.start, node.end, json.dumps(number)))
            what.append("%s%s %s -> %s" % (where, key, json.dumps(node.value),
                                           json.dumps(number)))
    return ["options: " + ", ".join(what)] if what else []


def _limit_edits(plan, mnode, anchor, indent, context, max_tokens):
    """Tell opencode how much room the server actually has.

    opencode never asks: it reads these two numbers from its own config and
    trusts them. "context" is what it thinks the window is, and "output" is
    both the max_tokens it sends and the room it holds back - it starts
    compacting at context minus output. Left stale, a 64k number against a
    262k server compacts at a quarter of the room there really is.

    A "limit" block can also carry an "input", and opencode uses that
    instead of "context" for the compaction sum whenever it is there
    (overflow.ts, usable()): `limit.input ? input - reserved : context -
    output`. A stale "input" therefore makes the context written here count
    for nothing, silently and in the one direction that hurts - it is
    smaller than the window, so sessions compact early and nothing looks
    broken. So it is removed rather than kept. Nothing else in the block is
    touched.
    """
    wanted = {}
    if context:
        wanted["context"] = int(context)
    if max_tokens:
        wanted["output"] = int(max_tokens)
    if not wanted:
        return []
    l_node = mnode.get("limit")
    old = dict((l_node.value if l_node else None) or {})
    what = ["%s %s -> %s" % (k, json.dumps(old.get(k)), json.dumps(v))
            for k, v in wanted.items() if old.get(k) != v]
    if "input" in old:
        what.append("input %s removed, it was shadowing the context"
                    % json.dumps(old["input"]))
    if not what:
        return []
    merged = {k: v for k, v in old.items() if k != "input"}
    merged.update(wanted)
    if l_node is None:
        plan.edits.append((anchor.end, anchor.end, ',\n%s"limit": %s'
                           % (indent, _render(merged, indent))))
    else:
        plan.edits.append((l_node.start, l_node.end, _render(merged, indent)))
    return ["limit: " + ", ".join(what)]


def _preset_max_tokens(candidates):
    """What the presets say a reply may run to, or "" if they cannot agree."""
    values = set()
    for preset in state.presets_for([c for c in candidates if c], "llamacpp"):
        value = (preset.get("settings") or {}).get("max_tokens")
        if value not in (None, ""):
            values.add(str(value).strip())
    return values.pop() if len(values) == 1 else ""


def _spec_for_config(model):
    """The Spec across every llama.cpp preset for this model. Presets can
    name different --chat-template-file files; if those disagree, opencode
    cannot know which server it is talking to."""
    presets = list(state.presets_for(
        [c for c in (model.id, model.gguf_path, model.label) if c], "llamacpp"))
    flags = {str((p.get("settings") or {}).get("extra_flags") or "")
             for p in presets} or {""}
    specs = [reasoning.spec_for(model, f) for f in sorted(flags)]
    first = specs[0]
    for other in specs[1:]:
        if (other.levels, other.kwargs, other.thinks, other.problem) != \
                (first.levels, first.kwargs, first.thinks, first.problem):
            return reasoning.Spec(problem=(
                "Its presets use different chat templates (%s vs %s), which "
                "accept different levels." % (first.source, other.source)))
    return first


def plan_sync(path=None, models=None, loaded=None):
    """Read opencode's config and work out the edits; writes nothing."""
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    root = parse(text)
    plan = Plan(path, text, CLIENT)
    if models is None:
        models = backends.get("llamacpp").list_models()
    # A single-model llama-server answers to any name, so the config may use
    # a loose file's name (Qwen3.6-35B-A3B-UD-Q4_K_XL) rather than its path.
    by_id = {m.label: m for m in models if m.source == "folder"}
    by_id.update({m.id: m for m in models})
    live = clientsync.live_by_port(loaded)
    plan.notes.extend(audit_file(path))
    providers = root.get("provider")
    if providers is None:
        plan.notes.append("No providers in %s." % path)
        return plan

    owned = set()                     # every "provider/model" that is ours
    new_variants = {}                 # "provider/model" -> (old, new) names
    for pid, pnode, _ in providers.members:
        base = str(((pnode.value or {}).get("options") or {}).get("baseURL") or "")
        port = local_port(base)
        if not (backends.LLAMACPP_PORT <= port < backends.LLAMACPP_PORT + 50):
            continue
        models_node = pnode.get("models")
        for mid, mnode, key_start in (models_node.members if models_node else []):
            name = "%s/%s" % (pid, mid)
            model = by_id.get(mid)
            if model is None:
                plan.skipped.append("%s: not a model Zoomies finds for "
                                    "llama.cpp." % name)
                continue
            sampling, why = _sampling_for_config(model)
            # Before anything is planned, because what is about to be
            # written is only worth reporting alongside the places it loses.
            # This runs even for an entry the sync then skips: opencode goes
            # on sending that entry's options either way.
            owned.add(name)
            plan.notes.extend(_audit_model(name, mid, mnode, sampling))
            spec = _spec_for_config(model)
            if spec.problem:
                plan.skipped.append("%s: %s" % (name, spec.problem))
                continue
            for note in spec.notes:
                plan.notes.append("%s: %s" % (mid, note))
            if sampling is None:
                # No single answer to write, so its options block is left as
                # it is - but the reasoning half of the sync still applies.
                plan.skipped.append("%s: options left alone, %s" % (name, why))
            elif not sampling:
                plan.notes.append(
                    "%s: no preset of its own holds sampling numbers, so "
                    "opencode is left sending none and whatever the server "
                    "was started with stands, unless a note above says "
                    "opencode has a guess of its own for this name. Save "
                    "them into its preset to pin them." % name)
            # Only a running server can say how much room there is. A preset
            # holds what was last saved, not what was launched - the context
            # is typed into the form without saving it back, and llama.cpp
            # can hand out less than was asked for - so writing a preset's
            # number here would talk a live server's window down to a figure
            # nobody chose. A model that is down keeps whatever opencode
            # already believes.
            running = live.get((port, mid))
            limits = (0, 0)
            if running:
                limits = (running.context, backends.max_tokens_for(
                    running.context, _preset_max_tokens(
                        [model.id, model.gguf_path, model.label])))
            _plan_model(plan, name, mid, mnode, spec, new_variants, sampling,
                        limits)

    _plan_agents(plan, root, new_variants)
    plan.notes.extend(_audit_agents(root, owned))
    return plan


def plan_limits(path=None, loaded=None):
    """Edits that put the running servers' real context into opencode.

    The context a model is serving is decided at load time and changes from
    one load to the next, so it is read back off the server rather than
    taken from a preset: llama.cpp can hand out less than was asked for, and
    what it handed out is what opencode has to believe.

    Only models that are up have their limits touched. An entry for
    something not loaded keeps whatever it has - it says nothing about a
    server that isn't there.

    The one thing done to every entry on a local port is _unquote_sampling:
    a sampling number saved as a string makes llama.cpp refuse every request
    for that model, and fixing it changes no value, so it does not wait for
    the full sync's button.
    """
    path = path or config_path()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    root = parse(text)
    plan = Plan(path, text, CLIENT)
    live = clientsync.live_by_port(loaded)
    providers = root.get("provider")
    if providers is None or not live:
        return plan

    for pid, pnode, _ in providers.members:
        base = str(((pnode.value or {}).get("options") or {}).get("baseURL") or "")
        port = local_port(base)
        if not port:
            continue
        models_node = pnode.get("models")
        for mid, mnode, key_start in (models_node.members if models_node else []):
            if not mnode.members:
                continue
            what = _unquote_sampling(plan, mnode)
            model = live.get((port, mid))
            if model is not None:
                indent = _indent_at(text, mnode.members[0][2])
                anchor = mnode.members[0][1]
                what = _limit_edits(
                    plan, mnode, anchor, indent, model.context,
                    backends.max_tokens_for(
                        model.context,
                        _preset_max_tokens([model.id, model.label]))) + what
            if what:
                plan.changed.append("%s/%s: %s" % (pid, mid, "; ".join(what)))
    return plan


def _plan_model(plan, name, mid, mnode, spec, new_variants, sampling=None,
                limits=(0, 0)):
    text = plan.text
    want_reason = bool(spec.thinks)
    want_variants = variants_for(mid, spec)
    old = mnode.value or {}
    what = []

    r_node, v_node = mnode.get("reasoning"), mnode.get("variants")
    anchor = r_node or (mnode.members[0][1] if mnode.members else None)
    if anchor is None:
        plan.skipped.append("%s: empty entry." % name)
        return
    indent = _indent_at(text, (mnode.members[0][2]))

    if r_node is None:
        plan.edits.append((anchor.end, anchor.end, ',\n%s"reasoning": %s'
                           % (indent, json.dumps(want_reason))))
        what.append("reasoning %s" % json.dumps(want_reason))
    elif old.get("reasoning") is not want_reason:
        plan.edits.append((r_node.start, r_node.end, json.dumps(want_reason)))
        what.append("reasoning %s -> %s" % (json.dumps(old.get("reasoning")),
                                             json.dumps(want_reason)))

    old_variants = old.get("variants") or {}
    if want_variants != old_variants:
        if not want_variants:
            _remove_member(plan, mnode, "variants")
        elif v_node is not None:
            plan.edits.append((v_node.start, v_node.end,
                               _render(want_variants, indent)))
        else:
            plan.edits.append((anchor.end, anchor.end, ',\n%s"variants": %s'
                               % (indent, _render(want_variants, indent))))
        shown = [k for k, v in want_variants.items() if not v.get("disabled")]
        what.append("variants %s" % (" / ".join(shown) or "none"))

    what += _limit_edits(plan, mnode, anchor, indent, *limits)
    what += _plan_options(plan, name, mnode, anchor, indent, sampling)
    if what:
        plan.changed.append("%s: %s" % (name, "; ".join(what)))
    new_variants[name] = (old_variants, want_variants)


def _remove_member(plan, obj, key):
    text = plan.text
    for i, (k, node, key_start) in enumerate(obj.members):
        if k != key:
            continue
        if i + 1 < len(obj.members):         # up to the next key
            start, end = key_start, obj.members[i + 1][2]
        elif i > 0:                          # from the previous value
            start, end = obj.members[i - 1][1].end, node.end
        else:                                # the only member, and its comma
            comma = re.match(r"\s*,", text[node.end:])
            start, end = key_start, node.end + (comma.end() if comma else 0)
        plan.edits.append((start, end, ""))
        return


def _plan_agents(plan, root, new_variants):
    agents = root.get("agent")
    for aname, anode, _ in (agents.members if agents else []):
        cfg = anode.value or {}
        target, chosen = cfg.get("model"), cfg.get("variant")
        if not chosen or target not in new_variants:
            continue
        old, new = new_variants[target]
        live = [k for k, v in new.items() if not v.get("disabled")]
        if chosen in live:
            continue
        before = ((old.get(chosen) or {}).get("chat_template_kwargs") or {})
        match = next((k for k in live if before and before.items() <= (
            new[k].get("chat_template_kwargs") or {}).items()), None)
        if match:
            vnode = anode.get("variant")
            plan.edits.append((vnode.start, vnode.end, json.dumps(match)))
            plan.changed.append("agent %s: variant %s -> %s (sends the same "
                                "settings)" % (aname, chosen, match))
        else:
            plan.skipped.append("agent %s: its variant %r is not one of %s's "
                                "levels (%s) - pick one." % (
                                    aname, chosen, target, " / ".join(live)))


# --------------------------------------------------------------------------
# where a value written here loses to something downstream
#
# opencode's config is not the only thing opencode reads, and an "options"
# block is not sent verbatim. Another config file, an agent, a variant, the
# provider's own handling of some option names, and opencode's sampling
# defaults for names it recognises can each beat a value written here - and
# none of them look broken from the config alone, which is the whole reason
# they are worth a report. The code each one comes from is named so it can
# be checked again when opencode changes.
# --------------------------------------------------------------------------

# What the openai-compatible provider does with an options block: it spreads
# it into the request body, then overwrites a handful of keys and reads four
# more as its own (openai-compatible-chat-language-model.ts, getArgs). A
# Zoomies value under any of these names never reaches llama.cpp.
OPTIONS_EATEN = {
    "user": "the provider claims it as its own user field",
    "reasoningEffort": "the provider re-emits it as reasoning_effort",
    "textVerbosity": "the provider re-emits it as verbosity",
    "thinking_budget": "the provider re-emits it after the spread",
    "reasoning_effort": "the provider overwrites it after the spread",
    "verbosity": "the provider overwrites it after the spread",
    "messages": "the provider overwrites it with the conversation",
    "tools": "the provider overwrites it with the tool definitions",
    "tool_choice": "the provider overwrites it with the tool choice",
}

# Everything a variant is for. A variant is merged over the options block
# (request.ts, prepare: base < model.options < agent.options < variant), so
# a sampling number parked in one silently outranks the model's own.
VARIANT_KEYS = ("chat_template_kwargs", "disabled")

# What an agent can set that outranks the model's options for the same
# reason. "temperature" and "topP" are not merged into the block at all -
# they are the ai-sdk's own parameters, and an agent's value replaces
# opencode's for them outright.
AGENT_OVERRIDES = ("options", "temperature", "topP")


def _opencode_sampling_guesses(model_id):
    """What opencode sends for this name when nothing is written for it.

    transform.ts picks temperature and top_p off the model id and hands them
    to the ai-sdk, which writes them into the body before the options block
    is spread over it. So a number Zoomies writes wins - but where Zoomies
    writes none, this is what the model gets, and not, as the sync's own
    note says, whatever the server was started with.

    Its top_k guesses are left out on purpose: the openai-compatible
    provider drops the ai-sdk's topK with an "unsupported" warning, so they
    reach nothing. Its gemini rules are left out too - they turn on a list
    of model-name patterns that means nothing to a local .gguf.
    """
    lowered = model_id.lower()
    out = {}
    for mark in ("north-mini-code", "glm-4.6", "glm-4.7", "minimax-m2"):
        if mark in lowered:
            out["temperature"] = 1
    if "kimi-k2" in lowered:
        out["temperature"] = 1 if any(
            s in lowered for s in ("thinking", "k2.", "k2p", "k2-5")) else 0.6
    for mark in ("minimax-m2", "kimi-k2.5", "kimi-k2p5", "kimi-k2-5"):
        if mark in lowered:
            out["top_p"] = 0.95
    return out


def _audit_model(name, mid, mnode, sampling):
    """What will be ignored or overruled for this one model."""
    out = []
    entry = mnode.value or {}
    options = entry.get("options") or {}

    for key in options:
        if key in OPTIONS_EATEN:
            out.append("%s: options.%s never reaches llama.cpp - %s."
                       % (name, key, OPTIONS_EATEN[key]))

    for level, body in (entry.get("variants") or {}).items():
        stray = [k for k in (body or {}) if k not in VARIANT_KEYS]
        if stray:
            out.append("%s: variant %r also sets %s, and a variant outranks "
                       "the options block - move it into the preset."
                       % (name, level, ", ".join(sorted(stray))))

    # What will be in the options block once this sync has run: what Zoomies
    # is about to write, or - when it has no single answer and leaves the
    # block alone - whatever is written there now. Either way a number in it
    # is spread over opencode's own guess and wins; it is only where nothing
    # is left that the guess decides.
    effective = sampling if sampling is not None else {
        _OPTION_ALIASES.get(k, k): v for k, v in options.items()}
    for key, value in _opencode_sampling_guesses(mid).items():
        if effective.get(key) is None:
            out.append("%s: nothing here sets %s, so opencode sends its own "
                       "%s %s for this name rather than leaving the server's "
                       "- save a %s into its preset to overrule it."
                       % (name, key, key, json.dumps(value), key))

    limit = entry.get("limit") or {}
    output = limit.get("output")
    if isinstance(output, (int, float)) and output > backends.MAX_TOKENS_CAP:
        out.append("%s: limit.output %s is above the %d opencode honours, so "
                   "it claims a length it never sends."
                   % (name, json.dumps(output), backends.MAX_TOKENS_CAP))
    # _limit_edits takes this out, but only for a model whose server is up -
    # that is the only thing allowed to say what the window is. For one that
    # is down it stays, still shadowing the context, so it is said instead.
    if "input" in limit:
        out.append("%s: limit.input %s is what opencode compacts against, "
                   "not limit.context - load the model and the sync will "
                   "take it out." % (name, json.dumps(limit["input"])))
    return out


def _audit_agents(root, owned):
    """Agents that outrank the options block of a model Zoomies owns."""
    out = []
    agents = root.get("agent")
    for aname, anode, _ in (agents.members if agents else []):
        cfg = anode.value or {}
        if cfg.get("model") not in owned or cfg.get("disable") is True:
            continue
        keys = [k for k in AGENT_OVERRIDES if cfg.get(k) is not None]
        if keys:
            out.append("agent %s: its %s outranks %s's own numbers."
                       % (aname, ", ".join(keys), cfg["model"]))
    return out


def audit_file(path=None):
    """Where this file is not the last word, before a model is even read.

    opencode merges config.json, then opencode.json, then opencode.jsonc out
    of its global folder, then $OPENCODE_CONFIG, then $OPENCODE_CONFIG_CONTENT
    and every opencode.json it finds walking up from the directory it was
    started in (config.ts, loadGlobal and load). Later wins, and the merge is
    per key, so a single temperature in a project's own config replaces this
    one and leaves everything else here standing - which is exactly the shape
    of drift that reads as a Zoomies bug.
    """
    path = path or config_path()
    out = []
    folder = config_folder()
    for name in GLOBAL_FILES:
        other = os.path.join(folder, name)
        if other == path or not os.path.exists(other):
            continue
        try:
            with open(other, encoding="utf-8") as f:
                root = parse(f.read())
        except (OSError, ValueError):
            out.append("%s sits beside the file being written and could not "
                       "be read; opencode merges it too." % name)
            continue
        claimed = [k for k in ("provider", "model", "small_model", "agent")
                   if root.get(k) is not None]
        if claimed:
            out.append("%s also sets %s. opencode merges it before this file, "
                       "so those lose - edits made there do nothing."
                       % (name, ", ".join(claimed)))
    if os.environ.get("OPENCODE_CONFIG_CONTENT"):
        out.append("OPENCODE_CONFIG_CONTENT is set, and opencode merges it "
                   "after every file - whatever is in it wins over this.")
    if not os.environ.get("OPENCODE_DISABLE_PROJECT_CONFIG"):
        out.append("A project's own opencode.json, in any directory opencode "
                   "is started in, is merged after this file and wins per "
                   "key. Zoomies cannot see those; set "
                   "OPENCODE_DISABLE_PROJECT_CONFIG to rule them out.")
    return out


def write(plan, backup=True):
    """Back up the config, then write the planned text. Returns the backup."""
    return clientsync.write(plan, backup, validate=parse)
