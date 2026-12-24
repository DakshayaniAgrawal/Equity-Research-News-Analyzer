import unittest
import csv
from unittest.mock import patch
from pathlib import Path
from engine import Index, parse

rows = parse(Path("demo.csv").read_bytes())


class Tests(unittest.TestCase):
    def test_local(self):
        index = Index(rows)
        with open("queries.csv") as f:
            cases = list(csv.DictReader(f))
        self.assertEqual((len(rows), len(cases)), (120, 60))
        for case in cases:
            self.assertEqual(index.search(case["question"])[0]["title"], case["expected_title"])

    def test_validation(self):
        self.assertRaises(ValueError, parse, b"title\na")
        self.assertEqual(len(parse(b"title,text\na,b\nc,B")), 1)

    @patch("langchain_openai.ChatOpenAI")
    @patch("langchain_openai.OpenAIEmbeddings")
    def test_cloud(self, embeddings, chat):
        embeddings.return_value.embed_documents.return_value = [[1,0],[0,1]]
        embeddings.return_value.embed_query.return_value = [0,2]
        chat.return_value.invoke.return_value.content = "Freight [1]"
        index = Index(rows[:2], "fake")
        hits = index.search("why costs?", 1)
        self.assertEqual(hits, [rows[1]])
        self.assertEqual(index.answer("why costs?", hits), "Freight [1]")
        self.assertIn("freight", str(chat.return_value.invoke.call_args))
