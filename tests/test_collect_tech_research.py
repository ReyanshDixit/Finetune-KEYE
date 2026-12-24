import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import collect_tech_research as r


class ResearchTests(unittest.TestCase):
    def test_license_allowlist(self):
        self.assertEqual(r.normalized_license("http://creativecommons.org/licenses/by/4.0"),"CC-BY-4.0")
        for uri in ("http://arxiv.org/licenses/nonexclusive-distrib/1.0/",
                    "https://creativecommons.org/licenses/by-nc/4.0/",None):
            self.assertIsNone(r.normalized_license(uri))

    def test_fail_closed_path_and_origin(self):
        for path in ("/tmp/raw","../private","docs/../private"):
            with self.assertRaises(ValueError):r.safe_relative(path)
        for url in ("http://arxiv.org/html/1","https://user@api.github.com/foo","https://evil.example/robots.txt"):
            with self.assertRaises(r.Blocked):r.Client.host(url)

    @unittest.skipUnless(importlib.util.find_spec("requests"),"install research requirements")
    def test_robot_denial_never_requests_content(self):
        client=r.Client()
        client._request=Mock(return_value=(200,b"User-agent: *\nDisallow: /\n",{}))
        with self.assertRaisesRegex(r.Blocked,"robots"):
            client.get("https://export.arxiv.org/api/query")
        self.assertEqual(client._request.call_count,1)
        self.assertEqual(client._request.call_args.args[0],"https://export.arxiv.org/robots.txt")

    @unittest.skipUnless(importlib.util.find_spec("requests"),"install research requirements")
    def test_robots_crawl_delay_overrides_default(self):
        client=r.Client()
        client._request=Mock(side_effect=[(200,b"User-agent: *\nCrawl-delay: 15\nAllow: /html\n",{}),(200,b"paper",{})])
        with patch("collect_tech_research.time.monotonic",side_effect=[1,2,16]),patch("collect_tech_research.time.sleep") as sleep:
            self.assertEqual(client.get("https://arxiv.org/html/2612.12345v1"),b"paper")
            sleep.assert_called_once_with(14)

    @unittest.skipUnless(importlib.util.find_spec("requests"),"install research requirements")
    def test_unauthorized_redirect_stops(self):
        client=r.Client()
        client.policy=Mock(return_value=(SimpleNamespace(crawl_delay=lambda _:0),404))
        client._request=Mock(return_value=(302,b"",{"Location":"https://example.com/secret"}))
        with self.assertRaises(r.Blocked):client.get("https://api.github.com/repos/a/b")
        self.assertEqual(client._request.call_count,1)

    @unittest.skipUnless(importlib.util.find_spec("defusedxml"),"install research requirements")
    def test_oai_metadata_cc0_and_filtered_categories(self):
        xml=b"""<OAI-PMH><ListRecords><record><metadata><arXiv><id>2612.12345</id>
        <title>Efficient language model fine-tuning</title><abstract>We study model training.</abstract>
        <categories>cs.CL cs.LG</categories><authors><author><keyname>Example</keyname><forenames>A</forenames></author></authors>
        <created>2026-12-20</created><license>http://arxiv.org/licenses/nonexclusive-distrib/1.0/</license>
        </arXiv></metadata></record></ListRecords></OAI-PMH>"""
        records=r.arxiv_metadata(xml)
        self.assertEqual(len(records),1)
        self.assertEqual(records[0]["metadata_license"],"CC0-1.0")
        self.assertIsNone(records[0]["paper_license"])
        self.assertFalse(records[0]["training_eligible"])
        self.assertEqual(r.arxiv_metadata(xml.replace(b"cs.CL cs.LG",b"math.AG")),[])

    def test_manifest_detects_tamper_and_rejects_unlicensed_document(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/"raw"
            c=r.Corpus(root)
            c.save("licenses/demo.txt",b"MIT License",kind="license_notice",source="https://github.com/a/b",
                   license="MIT",revision="a"*40)
            c.save("docs/demo.md",b"Technical document",kind="technical_document",
                   source="https://raw.githubusercontent.com/a/b/"+'a'*40+"/README.md",
                   license="MIT",revision="a"*40,notice="licenses/demo.txt")
            c.finish([],source_notes={})
            self.assertEqual(r.verify(root)["verified_files"],3)
            (root/"docs/demo.md").write_text("modified")
            with self.assertRaises(ValueError):r.verify(root)
        with tempfile.TemporaryDirectory() as folder:
            c=r.Corpus(Path(folder)/"raw")
            c.save("docs/demo.md",b"no license",kind="technical_document",source="https://example.com",
                   license=None,revision=None)
            with self.assertRaises(ValueError):c.finish([],source_notes={})


if __name__=="__main__":unittest.main()
