"""Unit and integration tests for the NovaCloud FAQ Chatbot."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from chatbot import FAQChatbot, TextPreprocessor
from server import make_handler

FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"


class TestTextPreprocessor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.prep = TextPreprocessor()

    def test_cleans_and_lemmatizes(self) -> None:
        tokens = self.prep.preprocess("How do I reset my forgotten passwords?!")
        self.assertIn("reset", tokens)
        self.assertIn("password", tokens)
        self.assertNotIn("how", tokens)
        self.assertNotIn("?!", tokens)

    def test_expands_contractions(self) -> None:
        normalized = self.prep.normalize_contractions("I can't log in to my account")
        self.assertIn("cannot", normalized)
        tokens = self.prep.preprocess("I can't log in to my account")
        self.assertIn("not", tokens)
        self.assertIn("account", tokens)


class TestFAQChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bot = FAQChatbot(FAQ_PATH)

    def test_paraphrased_questions_match_expected_faqs(self) -> None:
        cases = [
            ("I forgot my login password, how do I recover it?", "faq-02"),
            ("How much does the Pro plan cost per month?", "faq-05"),
            ("Can I get my money back if I cancel?", "faq-08"),
            ("What is the biggest file size I can upload?", "faq-10"),
            ("How do I turn on two factor authentication?", "faq-17"),
            ("Do you have a REST API or Python SDK?", "faq-21"),
            ("How do I restore a deleted file from trash?", "faq-13"),
        ]
        for query, expected_id in cases:
            with self.subTest(query=query):
                res = self.bot.answer(query)
                self.assertTrue(res.answered)
                self.assertIsNotNone(res.matched_faq)
                self.assertEqual(res.matched_faq.id, expected_id)
                self.assertGreaterEqual(res.confidence, 0.16)

    def test_small_talk_intents(self) -> None:
        greeting = self.bot.answer("Hello!")
        self.assertTrue(greeting.answered)
        self.assertIsNone(greeting.matched_faq)
        self.assertEqual(greeting.confidence, 1.0)

        thanks = self.bot.answer("Thanks so much")
        self.assertTrue(thanks.answered)

    def test_unrelated_query_triggers_fallback(self) -> None:
        res = self.bot.answer("What is the recipe for chocolate chip cookies?")
        self.assertFalse(res.answered)
        self.assertIsNone(res.matched_faq)
        self.assertTrue(len(res.suggestions) > 0)

    def test_empty_query(self) -> None:
        res = self.bot.answer("   ")
        self.assertFalse(res.answered)
        self.assertEqual(res.confidence, 0.0)


class TestWebServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bot = FAQChatbot(FAQ_PATH)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(bot))
        cls.port = cls.server.server_port
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_get_homepage_and_faqs(self) -> None:
        with self.opener.open(f"http://127.0.0.1:{self.port}/") as resp:
            self.assertEqual(resp.status, 200)
            html = resp.read().decode("utf-8")
            self.assertIn("NovaCloud FAQ Chatbot", html)

        with self.opener.open(f"http://127.0.0.1:{self.port}/api/faqs") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["product"], "NovaCloud")
            self.assertEqual(data["total"], 22)

    def test_post_chat_endpoint(self) -> None:
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/chat",
            data=json.dumps({"message": "Is my data encrypted with AES?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(data["answered"])
            self.assertEqual(data["matched_category"], "Security & Privacy")
            self.assertIn("AES-256", data["reply"])


if __name__ == "__main__":
    unittest.main()
