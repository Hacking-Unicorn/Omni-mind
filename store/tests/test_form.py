#!/usr/bin/env python3
"""formation name grammar + declared value ceiling — attack
wave 1 fix rung 2, finds F7 and F15.

F7: form()'s name check admitted backslash names, and
construct() fed the name into an re.subn REPLACEMENT STRING,
where backslash escapes are live — `back\\1slash` crashed
formation with an uncaught re.error (no verdict record), and
`back\\g<0>slash` silently corrupted the candidate's
provenance-bearing title line while passing the format leg.
The fix agrees the grammar and the mechanism: the name grammar
rejects backslashes, and construct() substitutes through a
callable so the replacement is literal text.

F15: the compile leg's hard-coded FAMILY_WORDS = 62 silently
capped formable values at 32767 (a value's literal takes a
second compiled word at 2**15), refusing admissible-looking
inputs under the misleading verdict "exit/words mismatch". The
fix declares the ceiling as an admissibility rule
(FAMILY_VALUE_MAX, checked beside the positive/duplicate
rules, with a verdict that names it); the compile leg remains
as the shape backstop. The boundary is pinned: 32767 passes
every pre-write leg, 32768 refuses at the declared ceiling.

The form() end-to-end tests are dry-runs (nothing is written);
each pays the provenance-verify precondition, so this suite is
slow by the store's own design.
"""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

STORE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STORE))

import form  # noqa: E402


def run_form(value, name):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = form.form(value, name, dry_run=True)
    return rc, json.loads(buf.getvalue())


class TestConstructSubstitutionIsLiteral(unittest.TestCase):
    """The mechanism half of F7, at construct() level (fast):
    a name carrying regex escapes is stamped literally."""

    @classmethod
    def setUpClass(cls):
        cls.fam = form.family()

    def title_of(self, text):
        return [ln for ln in text.splitlines()
                if ln.startswith("// MEM_")][0]

    def test_group_reference_name_does_not_crash(self):
        text = form.construct(9, "back\\1slash", 12345, self.fam,
                              "2026-12-06")
        self.assertIn('("back\\1slash")', self.title_of(text))

    def test_whole_match_name_does_not_corrupt(self):
        text = form.construct(9, "back\\g<0>slash", 12345,
                              self.fam, "2026-12-06")
        title = self.title_of(text)
        self.assertIn('("back\\g<0>slash")', title)
        # The corruption signature: mem_0's own title embedded
        # in the candidate's title.
        self.assertNotIn('("greeting")', title)


class TestNameGrammar(unittest.TestCase):
    """The grammar half of F7, end-to-end through form()."""

    def test_backslash_names_abort_as_bad_name(self):
        for value, name in ((7777, "back\\1slash"),
                            (7778, "back\\g<0>slash")):
            rc, rec = run_form(value, name)
            self.assertEqual(rc, 2, rec.get("verdict"))
            self.assertEqual(rec["verdict"], "ABORT: bad name")


class TestValueCeiling(unittest.TestCase):
    """F15: the boundary, both sides, through form()."""

    def test_largest_in_family_value_passes(self):
        rc, rec = run_form(form.FAMILY_VALUE_MAX, "boundary name")
        self.assertEqual(rc, 0, rec.get("verdict"))
        self.assertTrue(rec["verdict"].startswith("DRY-RUN"))
        self.assertEqual(rec["leg_compile"]["bc_words"],
                         form.FAMILY_WORDS)

    def test_first_over_ceiling_value_refuses_loudly(self):
        rc, rec = run_form(form.FAMILY_VALUE_MAX + 1,
                           "boundary name")
        self.assertEqual(rc, 2, rec.get("verdict"))
        self.assertIn("ceiling", rec["verdict"])
        self.assertIn(str(form.FAMILY_VALUE_MAX), rec["verdict"])
        self.assertNotIn("REJECT (compile)", rec["verdict"])

    def test_wave_control_case_refuses_at_the_ceiling(self):
        rc, rec = run_form(777001, "plain name")
        self.assertEqual(rc, 2, rec.get("verdict"))
        self.assertIn("ceiling", rec["verdict"])


if __name__ == "__main__":
    unittest.main()
