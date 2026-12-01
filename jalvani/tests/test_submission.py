import csv
import io
import unittest

from fastapi.testclient import TestClient
from deployment.app import app
from backend.submission import export, input_rows


class SubmissionTests(unittest.TestCase):
    def test_round_trip(self):
        data = 'Id,text\r\n001,"Climate, change"\r\n০২,জলবায়ু\r\n०३,"जलवायु\nपरिवर्तन"\r\n'.encode("utf-8-sig")
        client=TestClient(app)
        response=client.post("/predict/csv",content=data)
        self.assertEqual(response.status_code,200)
        out=list(csv.reader(io.StringIO(response.content.decode())))
        self.assertEqual(out[0],["Id","label"])
        self.assertEqual([r[0] for r in out[1:]],["001","০২","०३"])
        for (_,text), (_,label) in zip(input_rows(data),out[1:]):
            self.assertEqual(label,client.post("/predict",json={"text":text}).json()["label"])
        self.assertEqual(client.get("/health").json()["model_loaded"],True)

    def test_invalid(self):
        for payload in [b"Id,text\na,x\na,y",b"Id,text\na, ",b"Id,text\n,x",b"id,text\na,b",b"Id,text",b'Id,text\na,"open']:
            self.assertEqual(TestClient(app).post("/predict/csv",content=payload).status_code,422)

    def test_label_mapping(self):
        for internal,official in [("AGREE","AGREES"),("DISAGREE","DISAGREES"),("NEUTRAL","NEUTRAL")]:
            self.assertEqual(export(b"Id,text\n001,text",lambda texts, progress=None:[internal] * len(texts)).decode().splitlines()[1],"001,"+official)

