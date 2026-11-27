"""check_report: the light structural check of report.md."""

import tempfile
import unittest
from pathlib import Path

from agentic_data_engineer.report_check import check_report

FILLER = "Documented decision with evidence. " * 15


def _report(*titles, body=FILLER):
    return "# Report\n\n" + "".join(f"## {title}\n\n{body}\n\n" for title in titles)


FULL = (
    "Modality and skill", "Target candidates", "Split strategy",
    "Validation results", "Limitations / assumptions",
)


class ReportCheckTests(unittest.TestCase):
    def _check(self, text, **kwargs):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "report.md"
            if text is not None:
                path.write_text(text, encoding="utf-8")
            return check_report(path, **kwargs)

    def test_complete_report_passes(self):
        self.assertEqual([], self._check(_report(*FULL)))

    def test_missing_report(self):
        self.assertIn("missing", self._check(None)[0])

    def test_short_report(self):
        problems = self._check(_report(*FULL, body="Done."))
        self.assertTrue(any("words" in problem for problem in problems))

    def test_missing_sections_are_named(self):
        problems = self._check(_report("Modality and skill", "Split strategy", "Notes") + FILLER * 3)
        self.assertIn("Target candidates", problems[0])
        self.assertIn("Validation results", problems[0])

    def test_empty_section(self):
        text = _report(*FULL[:-1]) + "## Limitations\n\n## Artifacts\n\n" + FILLER
        self.assertIn("empty sections for: Limitations and assumptions", self._check(text)[0])

    def test_subsection_text_counts_for_its_parent(self):
        text = _report(*FULL[1:]) + "## Modality and skill\n\n### Evidence\n\n" + FILLER
        self.assertEqual([], self._check(text))

    def test_headings_in_code_blocks_do_not_count(self):
        text = _report(*FULL[1:]) + FILLER + "\n```\n## Modality and skill\n```\n"
        self.assertIn("Modality and skill", self._check(text)[0])

    def test_augmentation_section_required_only_when_enabled(self):
        self.assertEqual([], self._check(_report(*FULL)))
        self.assertIn("Augmentation", self._check(_report(*FULL), augmentation=True)[0])
        self.assertEqual([], self._check(_report(*FULL, "Augmentation"), augmentation=True))


if __name__ == "__main__":
    unittest.main()
