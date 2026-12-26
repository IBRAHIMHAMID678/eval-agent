import unittest

from eval_agent.corrector import apply_corrections
from eval_agent.schemas import Correction


class CorrectorTests(unittest.TestCase):
    def test_corrects_number_from_source(self):
        answer = "Revenue grew to 4.2 million in 2025."
        sources = ["Report: Revenue grew to 3.8 million in 2025."]
        proposed = [
            Correction(
                original_text="4.2 million",
                corrected_text="3.8 million",
                status="corrected",
                source_evidence="Revenue grew to 3.8 million in 2025",
            )
        ]
        corrected, items = apply_corrections(answer, proposed, sources)
        self.assertEqual(corrected, "Revenue grew to 3.8 million in 2025.")
        self.assertEqual(items[0].status, "corrected")

    def test_flags_when_source_has_no_number(self):
        answer = "The beta had 10,000 testers."
        sources = ["Press release: The app launched in June 2022."]
        proposed = [
            Correction(
                original_text="10,000 testers",
                corrected_text=None,
                status="flagged",
                recommendation="Remove the tester count or verify it with the product team.",
            )
        ]
        corrected, items = apply_corrections(answer, proposed, sources)
        self.assertEqual(corrected, answer)
        self.assertEqual(items[0].status, "flagged")
        self.assertIn("Remove the tester count", items[0].recommendation)

    def test_rejects_invented_correction(self):
        answer = "Revenue grew to 4.2 million in 2025."
        sources = ["Report: Revenue grew in 2025."]
        proposed = [
            Correction(
                original_text="4.2 million",
                corrected_text="9.9 million",
                status="corrected",
                source_evidence="Revenue grew to 9.9 million in 2025",
            )
        ]
        corrected, items = apply_corrections(answer, proposed, sources)
        self.assertEqual(corrected, answer)
        self.assertEqual(items[0].status, "flagged")
        self.assertIsNone(items[0].corrected_text)


if __name__ == "__main__":
    unittest.main()
