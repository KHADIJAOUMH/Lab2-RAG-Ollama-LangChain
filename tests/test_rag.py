import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as api
from generation import ABSTENTION, validate_answer
from ingest import chunks, extract_pdf
from retrieval import diversify, fuse, retrieve
from storage import activate, get_active, keyword_search


class ChunkTests(unittest.TestCase):
    def test_300_words(self):
        result = list(chunks("x " * 300))
        self.assertEqual([len(p.split()) for p in result], [160, 160, 44])

    def test_overlap_and_boundaries(self):
        result = [p.split() for p in chunks(" ".join(map(str, range(300))))]
        self.assertEqual(result[0][-32:], result[1][:32])
        self.assertEqual(result[1][-32:], result[2][:32])
        self.assertEqual(len(list(chunks("x " * 160))), 1)
        self.assertEqual(list(chunks("")), [])

    def test_invalid_parameters_and_pdf(self):
        with self.assertRaises(ValueError):
            list(chunks("abc", 2, 2))
        with self.assertRaises(ValueError):
            extract_pdf(b"not a pdf")

    def test_physical_pages(self):
        # Génère un PDF synthétique de deux pages, sans document externe.
        from pypdf import PdfWriter
        from pypdf.generic import (DecodedStreamObject, DictionaryObject,
                                  NameObject)
        writer = PdfWriter()
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        for text in ("first physical page", "second physical page"):
            page = writer.add_blank_page(width=400, height=400)
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 300 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = writer._add_object(stream)
        buf = io.BytesIO()
        writer.write(buf)
        self.assertEqual(extract_pdf(buf.getvalue(), "test.pdf"), [
            ("test.pdf", 1, "first physical page"),
            ("test.pdf", 2, "second physical page"),
        ])


class StorageTests(unittest.TestCase):
    def test_active_and_keyword_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "index.sqlite3"
            self.assertIsNone(get_active(db))
            activate("first", [("a.pdf", 1, "attention masking")], "model", db)
            activate("second", [("b.pdf", 3, "cache storage"), ("b.pdf", 4, "HTTP cache reuse")], "model", db)
            self.assertEqual(get_active(db)["filename"], "b.pdf")
            self.assertEqual(keyword_search("second", "attention", db_path=db), [])
            results = keyword_search("second", "cache storage", db_path=db)
            self.assertEqual(results[0]["filename"], "b.pdf")
            self.assertEqual(results[0]["page"], 3)


class RetrievalTests(unittest.TestCase):
    def test_rrf(self):
        pool, scores = fuse([1, 2, 3], [2, 3])
        self.assertEqual(pool[0], 2)
        self.assertAlmostEqual(scores[2], 1/62 + 1/61)

    def test_mmr_promotes_diverse(self):
        pool = [1, 2, 3]
        scores = {1: 1, 2: .99, 3: .90}
        vectors = {1: [1,0], 2: [1,0], 3: [0,1]}
        self.assertEqual(diversify(pool, scores, vectors, 2, .7), [1,3])
        self.assertEqual(diversify(pool, scores, vectors, 2, 1), [1,2])
        self.assertEqual(diversify(pool, scores, vectors, 2, 0), [1,3])

    def test_retrieval_fake_store(self):
        from types import SimpleNamespace
        class FakeStore:
            def similarity_search(self, question, k):
                return [SimpleNamespace(metadata={"passage_id":i,"filename":"a.pdf","page":i},
                                        page_content=f"passage {i}") for i in [1,2,3][:k]]
            def get(self, ids, include):
                return {"ids": ids, "embeddings":[[1,0] if i in ("1","2") else [0,1] for i in ids]}
        fake = FakeStore()
        with patch("storage.keyword_search", return_value=[]):
            dense = retrieve(fake, "test", "question", k=2)
            self.assertEqual(dense["metadata"]["selected_ids"], [1,2])
            hybrid = retrieve(fake, "test", "question", "hybrid", 2, True, .7)
            self.assertEqual(hybrid["metadata"]["selected_ids"], [1,3])
            self.assertEqual(hybrid["passages"][1]["base_rank"], 3)


class GenerationTests(unittest.TestCase):
    def test_citations(self):
        passages = [{"id": 4}, {"id": 8}]
        self.assertEqual(validate_answer("Fact [4].", passages)["status"], "answered")
        self.assertEqual(validate_answer("Fact [5].", passages)["status"], "rejected")
        self.assertEqual(validate_answer("No citation.", passages)["status"], "rejected")
        self.assertEqual(validate_answer(ABSTENTION, passages)["status"], "abstained")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def test_no_index_and_validation(self):
        with patch.object(api, "get_active", return_value=None):
            self.assertEqual(self.client.post("/retrieve", json={"question":"test"}).status_code, 503)
            self.assertEqual(self.client.post("/ask", json={"question":"test", "k":0}).status_code, 422)
            self.assertEqual(self.client.post("/ask", json={"question":"test", "mmr":True}).status_code, 422)

    def test_index_and_query_mocked(self):
        rows = [("test.pdf", 2, "a cited passage")]
        active = {"collection": "rag_mock", "filename":"test.pdf", "embedding_model":api.MODEL}
        retrieval = {"passages":[{"id": 1, "filename":"test.pdf","page":2,"excerpt":"a cited passage","base_rank":1}],
                     "metadata":{"selected_ids":[1]}}
        with patch.object(api, "extract_pdf", return_value=rows), patch.object(api, "open_collection"), patch.object(api, "add_passages"), patch.object(api, "activate"):
            r = self.client.post("/index", files={"file": ("test.pdf", b"%PDF-", "application/pdf")})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["passage_count"], 1)
        with patch.object(api, "get_active", return_value=active), patch.object(api, "open_collection"), patch.object(api, "retrieve", return_value=retrieval), patch.object(api, "generate", return_value={"answer":"Fact [1].","status":"answered","citation_ids":[1],"raw_answer":"Fact [1]."}):
            r = self.client.post("/retrieve", json={"question":"What?"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["passages"][0]["page"], 2)
            r = self.client.post("/ask", json={"question":"What?"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["status"], "answered")
        with patch.object(api, "get_active", return_value={**active, "embedding_model":"different"}):
            self.assertEqual(self.client.post("/retrieve", json={"question":"test"}).status_code, 409)


if __name__ == "__main__":
    unittest.main()
