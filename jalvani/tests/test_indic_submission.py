import csv
import io
import unittest

from backend.indic import MODEL, predict_batch
from backend.submission import LABEL_FORMATS, export


@unittest.skipUnless(MODEL.is_file(), "Indic checkpoint is required for this integration test")
class IndicSubmissionTests(unittest.TestCase):
    def test_bilingual_export(self):
        source = 'Id,text\r\n001,"जलवायु परिवर्तन, गंभीर है।"\r\n০২,"জলবায়ু পরিবর্তন\nগুরুতর সমস্যা।"\r\n'
        payload = source.encode("utf-8-sig")
        for style in ("Submission", "Indic archive"):
            result = export(payload, predict_batch, style)
            rows = list(csv.reader(io.StringIO(result.decode("utf-8"))))
            self.assertEqual(rows[0], ["Id", "label"])
            self.assertEqual([r[0] for r in rows[1:]], ["001", "০২"])
            self.assertTrue(all(r[1] in LABEL_FORMATS[style].values() for r in rows[1:]))

