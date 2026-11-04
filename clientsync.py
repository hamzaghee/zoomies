r"""
Zoomies - what every client it keeps in step needs, in one place.

Three clients read a context window out of their own config file and never
ask the server: opencode, dsh and Hermes. Each one therefore needs the same
four things, and before this module each one had its own copy of them:

  * which local port an endpoint names, so a provider block can be matched
    to a server;
  * a digest of the config file, so the poll notices an edit made by
    anything else;
  * a plan - the edits worked out against the text, applied only on the way
    out, so nothing is half-written;
  * an atomic write, with the previous version kept.

The copies had drifted. opencode's write kept a backup and validated the
result; dsh's kept a backup and validated nothing; Hermes's validated when
PyYAML happened to be importable. With backup=False - which is how the poll
calls all three - opencode kept one rolling copy and the other two kept
nothing at all, so the one write that happens unattended, on every load, was
the one with nothing to go back to. They agree here: a dated copy when a
person asked for the write, one rolling copy when the poll did it.

The clients keep their own file formats and their own idea of what is worth
writing. Only the parts that were the same in all three live here.
"""

import hashlib
import os
import re
import time

import backends

# A client's config points at a server by URL; this is what says whether
# that URL is one of ours and, if so, which port. Anything else - a hosted
# provider, a LAN address - is somebody else's business and is never touched.
LOCAL_URL = re.compile(r"^https?://(?:127\.0\.0\.1|localhost):(\d+)")


def local_port(endpoint):
    """The port this endpoint serves on, or 0 if it is not local."""
    match = LOCAL_URL.match(str(endpoint or ""))
    return int(match.group(1)) if match else 0


def config_stamp(path):
    """A digest of the config file, or None if it is not there.

    The sync on the poll compares this alongside the running servers, so a
    config changed by anything else - a hand edit, the full sync, a
    half-saved file that would not parse - is looked at again instead of
    waiting for a server to come or go.

    The contents rather than the modified time, because the edits that
    matter most here keep both: 65536 and 90112 are the same eight bytes,
    and Windows moves a file's timestamp in steps of about 16 ms, so a write
    in the same step as the last reading would leave no mark at all.
    """
    try:
        with open(path, "rb") as f:
            return hashlib.blake2b(f.read(), digest_size=16).digest()
    except OSError:
        return None


class Plan:
    """The edits for one sync, as (start, end, replacement) on the text.

    Nothing is written while the edits are being worked out: a config that
    turns out to be half ours and half somebody else's is then left exactly
    as it was, rather than carrying the first two changes of five.
    """

    def __init__(self, path, text, client=""):
        self.path, self.text, self.client = path, text, client
        self.edits = []         # (start, end, replacement)
        self.changed = []       # "what moved, and to what"
        self.skipped = []       # "why this one was left alone"
        self.notes = []

    @property
    def new_text(self):
        out = self.text
        for start, end, repl in sorted(self.edits, key=lambda e: e[0],
                                       reverse=True):
            out = out[:start] + repl + out[end:]
        return out

    def summary(self):
        parts = []
        if self.changed:
            parts.append("Will change:\n"
                         + "\n".join("  " + c for c in self.changed))
        else:
            parts.append("Nothing to change - %s already matches."
                         % (self.client or "it"))
        if self.skipped:
            parts.append("Left alone:\n"
                         + "\n".join("  " + s for s in self.skipped))
        if self.notes:
            parts.append("Notes:\n" + "\n".join("  " + n for n in self.notes))
        return "\n\n".join(parts)


def live_by_port(loaded=None, backend="llamacpp"):
    """{(port, name): model} for every server of this backend that is up.

    Keyed by both the id and the label because a config may name a loose
    .gguf by either, and a single-model llama-server answers to any name.
    A model with no context is left out: it has nothing to say about a
    window.
    """
    if loaded is None:
        loaded = backends.get(backend).list_loaded()
    live = {}
    for model in loaded:
        port = local_port(model.endpoint)
        if model.backend != backend or not model.context or not port:
            continue
        for key in (model.id, model.label):
            if key:
                live[(port, key)] = model
    return live


def write(plan, backup=True, validate=None):
    """Back up the config, then write the planned text. Returns the backup.

    validate is handed the new text before anything is written, and should
    raise if the result is something the client could not read: a bad edit
    then fails here, loudly, instead of quietly leaving the client with a
    config it cannot load.

    backup=False keeps one rolling copy instead of a dated one: the sync
    that runs on every load would otherwise fill the folder with them.
    """
    if not plan.edits:
        return None
    new_text = plan.new_text
    if validate is not None:
        validate(new_text)
    saved = ("%s.bak-%s" % (plan.path, time.strftime("%Y%m%d-%H%M%S"))
             if backup else plan.path + ".bak-auto")
    with open(saved, "w", encoding="utf-8", newline="") as f:
        f.write(plan.text)
    tmp = plan.path + ".zoomies-tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    os.replace(tmp, plan.path)
    return saved


# --------------------------------------------------------------------------
# YAML by the line - dsh and Hermes both keep their settings in YAML whose
# comments explain why each number is what it is, so the values move and the
# layout around them is left alone. A round-trip through a YAML library
# would throw the comments away.
# --------------------------------------------------------------------------

def section_span(text, name):
    """(start, end) of a top-level block, ending at the next top-level key."""
    head = re.search(r"^%s:[ \t]*$" % re.escape(name), text, re.M)
    if not head:
        return None
    nxt = re.search(r"^[^\s#][^\n]*$", text[head.end():], re.M)
    if not nxt:
        return head.end(), len(text)
    return head.end(), head.end() + nxt.start()


def scalar_edit(plan, text, span, key, value, label, indent):
    """Replace `key: <value>` at `indent` inside `span`.

    True when an edit was queued, False when the value already matches, and
    None when the key is not there at all - which the caller has to decide
    about, because an absent key means the client falls back to its own
    default rather than to anything we wrote, and those defaults are far
    past anything a local server serves.

    The indent is matched exactly, because that is the only thing telling a
    section-level `maxTokens` apart from a per-model one.
    """
    pat = re.compile(r"^( {%d}%s:[ \t]*)(.*?)[ \t]*$" % (indent, re.escape(key)),
                     re.M)
    for m in pat.finditer(text, span[0], span[1]):
        if m.group(2) == str(value):
            return False
        plan.edits.append((m.start(2), m.end(2), str(value)))
        plan.changed.append("%s: %s -> %s"
                            % (label, m.group(2) or "unset", value))
        return True
    return None


def check_yaml(text):
    """Raise if this is not YAML the client could load.

    PyYAML is not something Zoomies requires, so it missing is not an error;
    it only means the check is skipped. When it is there, a bad edit fails
    here rather than quietly leaving the client with a config it cannot
    read - and the client is then the only thing that cannot tell Zoomies
    what went wrong, because it will not start.
    """
    try:
        import yaml
    except ImportError:
        return
    try:
        yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError("refusing to write: the result would not parse as "
                         "YAML (%s)" % exc)


def yaml_single(value):
    """A YAML single-quoted scalar: backslashes literal, quotes doubled.

    The model ids here are Windows paths, because Zoomies starts llama.cpp
    with `--alias <full gguf path>` and that alias is the id the server
    advertises. Single quotes are the only style that carries a backslash
    through without escaping it.
    """
    return "'" + str(value).replace("'", "''") + "'"


def unquote(raw):
    """The value of a YAML scalar as written on one line."""
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        inner = raw[1:-1]
        return inner.replace("''", "'") if raw[0] == "'" else inner
    return raw
