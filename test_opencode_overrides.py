r"""
Zoomies - the places a number written into opencode does not decide anything.

    python -m unittest test_opencode_overrides -v

Nothing is loaded and nothing is contacted: the config is a temporary file,
the "servers" are plain objects, and the helpers that would go reading
presets and chat templates off this machine are stubbed.

Writing a value and the value being used are two different things, and the
gap between them is silent in every case held here. opencode merges several
config files; an agent and a variant both outrank a model's own options; its
openai-compatible provider drops some option names and overwrites others;
and it has sampling defaults of its own that it picks off the model's name.
Each of those makes a correct write do nothing, with nothing in the config
to show it - which is the shape of the bug this suite exists to keep caught.
"""

import os
import tempfile
import unittest

import backends
import clientsync
import opencode
import reasoning

# One provider on a Zoomies port with a model whose name opencode recognises
# (anything containing "glm-4.7" gets temperature 1 of its own) and one it
# does not.
CONFIG = """\
{
  "provider": {
    "zoomies": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "GLM-4.7-Flash": {
          "name": "the one opencode has an opinion about",
          "limit": { "context": 65536, "output": 16384 }
        },
        "plain-9b": {
          "name": "the one it does not",
          "limit": { "context": 65536, "output": 16384 }
        }
      }
    }
  }
}
"""


class Server:
    """A llama.cpp server as backends.list_loaded() describes one."""

    def __init__(self, label, context, port=8080, id=None, source="folder"):
        self.label = label
        self.id = id or label
        self.gguf_path = self.id
        self.context = context
        self.endpoint = "http://127.0.0.1:%d" % port
        self.backend = "llamacpp"
        self.source = source


class WithAConfig(unittest.TestCase):
    """A temporary config, and none of the machine behind it."""

    text = CONFIG

    def setUp(self):
        handle, self.path = tempfile.mkstemp(suffix=".jsonc")
        os.close(handle)
        self.write(self.text)
        self.addCleanup(os.unlink, self.path)
        self.patch(opencode, "_spec_for_config", lambda model: reasoning.Spec())
        self.patch(opencode, "_sampling_for_config", lambda model: ({}, ""))
        self.patch(opencode, "_preset_max_tokens", lambda candidates: "")
        # audit_file() goes looking for the real ~/.config/opencode; the
        # temporary config is not in it, and what is in it is not this
        # suite's business.
        self.patch(opencode, "audit_file", lambda path=None: [])

    def patch(self, module, name, value):
        original = getattr(module, name)
        setattr(module, name, value)
        self.addCleanup(setattr, module, name, original)

    def write(self, text):
        with open(self.path, "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def models(self):
        return [Server("GLM-4.7-Flash", 0), Server("plain-9b", 0)]

    def notes(self, **kwargs):
        kwargs.setdefault("models", self.models())
        kwargs.setdefault("loaded", [])
        return opencode.plan_sync(self.path, **kwargs).notes

    def note_about(self, fragment, **kwargs):
        """The one note mentioning this, or None - and never two."""
        hits = [n for n in self.notes(**kwargs) if fragment in n]
        self.assertLessEqual(len(hits), 1, hits)
        return hits[0] if hits else None


class TheSamplingOpencodeDecidesItself(WithAConfig):
    """transform.ts picks temperature and top_p off the model id and sends
    them as the ai-sdk's own parameters. The options block is spread over
    them, so a number Zoomies writes wins - but where nothing is written,
    opencode's guess is what the model gets, which is not what "the server's
    own values stand" means."""

    def test_the_guess_is_reported_when_nothing_covers_it(self):
        note = self.note_about("opencode sends its own temperature")
        self.assertIsNotNone(note)
        self.assertIn("GLM-4.7-Flash", note)

    def test_a_name_opencode_has_no_opinion_about_is_quiet(self):
        guessed = [n for n in self.notes() if "sends its own" in n]
        self.assertTrue(guessed)
        for note in guessed:
            self.assertIn("GLM-4.7-Flash", note)

    def test_a_number_about_to_be_written_covers_it(self):
        self.patch(opencode, "_sampling_for_config",
                   lambda model: ({"temperature": 0.7}, ""))
        self.assertIsNone(self.note_about("opencode sends its own temperature"))

    def test_a_number_already_there_covers_it_when_the_block_is_left_alone(self):
        """Presets that disagree leave the block as written, and what is
        written there still beats the guess."""
        self.write(CONFIG.replace(
            '"name": "the one opencode has an opinion about",',
            '"options": { "temperature": 0.7 },'))
        self.patch(opencode, "_sampling_for_config",
                   lambda model: (None, "its presets disagree."))
        self.assertIsNone(self.note_about("opencode sends its own temperature"))

    def test_a_block_about_to_be_emptied_does_not_count_as_cover(self):
        """With no preset numbers the options block is removed, so what is
        in it now says nothing about what will be sent."""
        self.write(CONFIG.replace(
            '"name": "the one opencode has an opinion about",',
            '"options": { "temperature": 0.7 },'))
        self.assertIsNotNone(self.note_about("opencode sends its own temperature"))

    def test_top_k_is_never_reported(self):
        """opencode guesses a topK for some names, but its openai-compatible
        provider drops the ai-sdk's topK with an "unsupported" warning, so
        the guess reaches nothing and is not worth saying."""
        self.assertEqual(opencode._opencode_sampling_guesses("minimax-m2-x")
                         .get("top_k"), None)

    def test_kimi_reads_its_own_two_defaults(self):
        self.assertEqual(
            opencode._opencode_sampling_guesses("kimi-k2-instruct")["temperature"],
            0.6)
        self.assertEqual(
            opencode._opencode_sampling_guesses("kimi-k2-thinking")["temperature"],
            1)


class TheOptionNamesTheProviderEats(WithAConfig):
    """The openai-compatible provider spreads the options block into the
    request body, then reads four names as its own and overwrites several
    more after the spread. A value under one of those never arrives."""

    def test_a_name_the_provider_claims_is_reported(self):
        self.write(CONFIG.replace(
            '"name": "the one it does not",',
            '"options": { "reasoningEffort": "high" },'))
        note = self.note_about("options.reasoningEffort")
        self.assertIsNotNone(note)
        self.assertIn("never reaches llama.cpp", note)

    def test_a_name_the_provider_overwrites_afterwards_is_reported(self):
        self.write(CONFIG.replace(
            '"name": "the one it does not",',
            '"options": { "reasoning_effort": "high" },'))
        self.assertIsNotNone(self.note_about("options.reasoning_effort"))

    def test_the_names_that_do_arrive_are_quiet(self):
        self.write(CONFIG.replace(
            '"name": "the one it does not",',
            '"options": { "top_k": 20, "min_p": 0.0, '
            '"repeat_penalty": 1.0, "chat_template_kwargs": {} },'))
        for note in self.notes():
            self.assertNotIn("never reaches llama.cpp", note)


class TheThingsThatOutrankTheOptionsBlock(WithAConfig):
    """request.ts merges base < model.options < agent.options < variant, so
    the last two win and neither is anywhere near the block that looks like
    it is in charge."""

    def test_a_variant_carrying_a_sampling_number_is_reported(self):
        self.write(CONFIG.replace(
            '"name": "the one it does not",',
            '"variants": { "off": { "temperature": 0.2 } },'))
        note = self.note_about("variant 'off'")
        self.assertIsNotNone(note)
        self.assertIn("outranks the options block", note)

    def test_a_variant_doing_only_its_job_is_quiet(self):
        self.write(CONFIG.replace(
            '"name": "the one it does not",',
            '"variants": { "off": { "chat_template_kwargs": '
            '{ "enable_thinking": false } }, "low": { "disabled": true } },'))
        for note in self.notes():
            self.assertNotIn("outranks the options block", note)

    def test_an_agent_setting_sampling_is_reported(self):
        self.write(CONFIG.rstrip().rstrip("}") + """,
  "agent": {
    "quick": { "model": "zoomies/plain-9b", "temperature": 0.1 }
  }
}
""")
        note = self.note_about("agent quick")
        self.assertIsNotNone(note)
        self.assertIn("temperature", note)

    def test_an_agent_pointed_somewhere_else_is_not_our_business(self):
        self.write(CONFIG.rstrip().rstrip("}") + """,
  "agent": {
    "quick": { "model": "anthropic/claude", "temperature": 0.1 }
  }
}
""")
        self.assertIsNone(self.note_about("agent quick"))

    def test_an_agent_that_is_switched_off_is_quiet(self):
        self.write(CONFIG.rstrip().rstrip("}") + """,
  "agent": {
    "quick": { "model": "zoomies/plain-9b", "temperature": 0.1,
               "disable": true }
  }
}
""")
        self.assertIsNone(self.note_about("agent quick"))


class TheInputThatShadowsTheContext(WithAConfig):
    """overflow.ts: `limit.input ? input - reserved : context - output`. A
    stale "input" therefore makes the context Zoomies writes count for
    nothing, and in the direction that hides itself - it is smaller than the
    window, so sessions compact early and nothing looks broken."""

    def limit(self, text, mid):
        root = opencode.parse(text)
        models = root.get("provider").get("zoomies").get("models")
        return next((n.value or {}).get("limit")
                    for k, n, _ in models.members if k == mid)

    def test_it_is_removed_when_the_context_is_written(self):
        self.write(CONFIG.replace(
            '"limit": { "context": 65536, "output": 16384 }',
            '"limit": { "context": 65536, "input": 32000, "output": 16384 }',
            1))
        plan = opencode.plan_limits(self.path, [Server("GLM-4.7-Flash", 90112)])
        self.assertEqual(self.limit(plan.new_text, "GLM-4.7-Flash"),
                         {"context": 90112, "output": 22528})

    def test_removing_it_is_said_out_loud(self):
        self.write(CONFIG.replace(
            '"limit": { "context": 65536, "output": 16384 }',
            '"limit": { "context": 65536, "input": 32000, "output": 16384 }',
            1))
        plan = opencode.plan_limits(self.path, [Server("GLM-4.7-Flash", 90112)])
        self.assertIn("input 32000 removed", plan.changed[0])

    def test_it_is_removed_even_when_the_context_was_already_right(self):
        """Nothing else about the entry has to change for this to matter."""
        self.write(CONFIG.replace(
            '"limit": { "context": 65536, "output": 16384 }',
            '"limit": { "context": 65536, "input": 32000, "output": 16384 }',
            1))
        plan = opencode.plan_limits(self.path, [Server("GLM-4.7-Flash", 65536)])
        self.assertEqual(self.limit(plan.new_text, "GLM-4.7-Flash"),
                         {"context": 65536, "output": 16384})

    def test_an_entry_without_one_is_written_exactly_as_before(self):
        plan = opencode.plan_limits(self.path, [Server("GLM-4.7-Flash", 90112)])
        self.assertEqual(self.limit(plan.new_text, "GLM-4.7-Flash"),
                         {"context": 90112, "output": 22528})

    def test_a_model_that_is_down_is_told_about_rather_than_edited(self):
        """Only a running server may say what the window is, so the sync
        cannot take this one out - it says so instead."""
        self.write(CONFIG.replace(
            '"limit": { "context": 65536, "output": 16384 }',
            '"limit": { "context": 65536, "input": 32000, "output": 16384 }',
            1))
        note = self.note_about("limit.input")
        self.assertIsNotNone(note)
        self.assertIn("GLM-4.7-Flash", note)


class TheOutputOpencodeWillNotHonour(WithAConfig):
    """maxOutputTokens() is min(limit.output, 32000), so a larger number in
    the file claims a length that is never sent."""

    def test_an_output_above_the_cap_is_reported(self):
        self.write(CONFIG.replace('"output": 16384', '"output": 64000', 1))
        note = self.note_about("limit.output")
        self.assertIsNotNone(note)
        self.assertIn(str(backends.MAX_TOKENS_CAP), note)

    def test_the_cap_itself_is_quiet(self):
        self.write(CONFIG.replace(
            '"output": 16384', '"output": %d' % backends.MAX_TOKENS_CAP, 1))
        self.assertIsNone(self.note_about("limit.output"))


class TheFileThatIsWritten(unittest.TestCase):
    """opencode merges config.json, then opencode.json, then opencode.jsonc,
    then $OPENCODE_CONFIG. Writing anything but the last of those that
    exists is writing a value that loses."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(self._clean)
        self._env = {k: os.environ.get(k) for k in
                     ("OPENCODE_CONFIG", "OPENCODE_CONFIG_CONTENT",
                      "OPENCODE_DISABLE_PROJECT_CONFIG")}
        for key in self._env:
            os.environ.pop(key, None)
        self.addCleanup(self._restore)
        original = opencode.config_folder
        opencode.config_folder = lambda: self.folder
        self.addCleanup(setattr, opencode, "config_folder", original)

    def _clean(self):
        for name in os.listdir(self.folder):
            os.unlink(os.path.join(self.folder, name))
        os.rmdir(self.folder)

    def _restore(self):
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def put(self, name, body="{}"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        return path

    def test_an_empty_folder_gets_the_file_opencode_reads_last(self):
        self.assertEqual(opencode.config_path(),
                         os.path.join(self.folder, "opencode.jsonc"))

    def test_the_last_existing_file_is_the_one_written(self):
        self.put("config.json")
        self.put("opencode.json")
        self.assertEqual(opencode.config_path(),
                         os.path.join(self.folder, "opencode.json"))

    def test_jsonc_beats_json(self):
        self.put("opencode.json")
        self.put("opencode.jsonc")
        self.assertEqual(opencode.config_path(),
                         os.path.join(self.folder, "opencode.jsonc"))

    def test_the_env_override_beats_the_whole_folder(self):
        self.put("opencode.jsonc")
        os.environ["OPENCODE_CONFIG"] = r"C:\elsewhere\opencode.json"
        self.assertEqual(opencode.config_path(), r"C:\elsewhere\opencode.json")

    def test_a_sibling_that_sets_a_provider_is_reported(self):
        self.put("opencode.jsonc")
        self.put("opencode.json", '{"provider": {"zoomies": {}}}')
        notes = opencode.audit_file()
        self.assertTrue(any("opencode.json also sets provider" in n
                            for n in notes), notes)

    def test_a_sibling_that_sets_nothing_we_write_is_quiet(self):
        self.put("opencode.jsonc")
        self.put("opencode.json", '{"theme": "dark"}')
        self.assertFalse(any("also sets" in n for n in opencode.audit_file()))

    def test_a_sibling_that_will_not_parse_is_still_reported(self):
        self.put("opencode.jsonc")
        self.put("opencode.json", "{ not json")
        self.assertTrue(any("could not be read" in n
                            for n in opencode.audit_file()))

    def test_config_content_wins_over_every_file(self):
        self.put("opencode.jsonc")
        os.environ["OPENCODE_CONFIG_CONTENT"] = '{"model": "x/y"}'
        self.assertTrue(any("OPENCODE_CONFIG_CONTENT" in n
                            for n in opencode.audit_file()))

    def test_project_configs_are_said_once_and_can_be_ruled_out(self):
        self.put("opencode.jsonc")
        self.assertTrue(any("project's own opencode.json" in n
                            for n in opencode.audit_file()))
        os.environ["OPENCODE_DISABLE_PROJECT_CONFIG"] = "1"
        self.assertFalse(any("project's own opencode.json" in n
                             for n in opencode.audit_file()))


class TheSharedWrite(unittest.TestCase):
    """clientsync.write: what every client gets, now that they share it.

    The poll writes with backup=False on every load. Before this, that meant
    a rolling copy for opencode and no copy at all for dsh and Hermes - so
    the one write nobody is watching was the one with nothing to go back to.
    """

    def setUp(self):
        handle, self.path = tempfile.mkstemp(suffix=".conf")
        os.close(handle)
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("before")
        self.addCleanup(self._clean)

    def _clean(self):
        folder = os.path.dirname(self.path)
        base = os.path.basename(self.path)
        for name in os.listdir(folder):
            if name.startswith(base):
                os.unlink(os.path.join(folder, name))

    def plan(self, edits=True):
        p = clientsync.Plan(self.path, "before", "test")
        if edits:
            p.edits.append((0, 6, "after"))
        return p

    def test_an_unattended_write_still_leaves_a_copy_behind(self):
        saved = clientsync.write(self.plan(), backup=False)
        self.assertEqual(saved, self.path + ".bak-auto")
        with open(saved, encoding="utf-8") as f:
            self.assertEqual(f.read(), "before")

    def test_a_write_somebody_asked_for_is_dated(self):
        saved = clientsync.write(self.plan(), backup=True)
        self.assertTrue(saved.startswith(self.path + ".bak-2"), saved)

    def test_a_plan_with_nothing_in_it_writes_nothing(self):
        self.assertIsNone(clientsync.write(self.plan(edits=False)))
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "before")

    def test_a_result_the_client_could_not_read_is_refused(self):
        def validate(text):
            raise ValueError("no")
        with self.assertRaises(ValueError):
            clientsync.write(self.plan(), validate=validate)
        with open(self.path, encoding="utf-8") as f:
            self.assertEqual(f.read(), "before")

    def test_the_summary_names_the_client_it_is_for(self):
        self.assertIn("test already matches", self.plan(edits=False).summary())


if __name__ == "__main__":
    unittest.main(verbosity=2)
