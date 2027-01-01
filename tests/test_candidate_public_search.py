import base64
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / 'src', ROOT / 'packages', ROOT / 'services'):
    sys.path.insert(0, str(path))

from orchestrator.retrieval import candidate_public_search, candidate_public_search_configured
from search_budget import NATIVE_SEARCH_SECONDS

SOURCE = {
    'source_name': 'wikipedia',
    'title': 'Synthetic public reference',
    'excerpt': 'A bounded public excerpt with source evidence.',
    'url': 'https://en.wikipedia.org/wiki/Synthetic_reference',
    'retrieved_at': '2025-01-01T00:00:00Z',
}
QUERY = 'What is Python?'


class CandidatePublicSearchTests(unittest.TestCase):
    def test_keyless_wikipedia_only_requires_public_opt_in(self):
        result = {'status': 'ok', 'results': [SOURCE]}
        with patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1'}, clear=True), \
                patch('orchestrator.retrieval.search_and_fetch', return_value=result) as search:
            self.assertTrue(candidate_public_search_configured())
            self.assertEqual(candidate_public_search(QUERY, raw_prompt=QUERY), result)
            search.assert_called_once_with(QUERY, fake_mode=False, fetch_pages=False, fast_budget_seconds=NATIVE_SEARCH_SECONDS)

    def test_verbose_public_queries_remove_only_explicit_search_wrappers(self):
        for raw, planned, expected in (
            ('Search Wikipedia for Python programming language.', 'Wikipedia for Python programming language.', 'Python programming language'),
            ('Search the web and explain what the Python programming language is, with a source.', 'and explain what the Python programming language is, with a source.', 'the Python programming language'),
            ('Search Wikipedia for latest Python release', 'Wikipedia for latest Python release', 'latest Python release'),
            ('Search the web and explain what Python is not.', 'and explain what Python is not.', 'and explain what Python is not.'),
            ('Who is the CEO of Synthetic Company right now?', 'Who is the CEO of Synthetic Company right now?', 'Who is the CEO of Synthetic Company right now?'),
        ):
            with self.subTest(raw=raw), patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1'}, clear=True), \
                    patch('orchestrator.retrieval.search_and_fetch', return_value={'status': 'ok', 'results': [SOURCE]}) as search:
                self.assertEqual(candidate_public_search(planned, raw_prompt=raw)['status'], 'ok')
                search.assert_called_once_with(expected, fake_mode=False, fetch_pages=False,
                                               fast_budget_seconds=NATIVE_SEARCH_SECONDS)

    def test_mwmbl_candidate_uses_broad_sources_and_preserves_explicit_wikipedia(self):
        broad = {'status': 'ok', 'results': [dict(SOURCE, source_name='mwmbl', url='https://www.nasa.gov/artemis-news/')]}
        with patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': 'mwmbl'}, clear=True), \
                patch('orchestrator.retrieval.search_and_fetch', return_value=broad) as search:
            self.assertTrue(candidate_public_search_configured())
            self.assertEqual(candidate_public_search('NASA Artemis', raw_prompt='Search the web for NASA Artemis'), broad)
            search.assert_called_once_with('NASA Artemis', fake_mode=False, fetch_pages=False, fast_budget_seconds=NATIVE_SEARCH_SECONDS)
        with patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': 'mwmbl'}, clear=True), \
                patch('orchestrator.retrieval.search_and_fetch', return_value={'status': 'ok', 'results': [SOURCE]}) as search:
            self.assertEqual(candidate_public_search('Wikipedia for Python', raw_prompt='Search Wikipedia for Python')['status'], 'ok')
            search.assert_called_once_with('Python', fake_mode=False, fetch_pages=False, fast_budget_seconds=NATIVE_SEARCH_SECONDS, provider='wikipedia')

    def test_inactive_unknown_and_fixture_providers_never_dispatch(self):
        for env in ({}, {'ASSISTANT_WEB_SEARCH': '0'}, *(
            {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': provider}
            for provider in ('fake', 'tavily', 'brave', 'serper', 'unknown')),
            {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': 'searxng', 'SEARXNG_BASE_URL': 'http://example.org'},
            {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': 'searxng', 'SEARXNG_BASE_URL': 'https://127.0.0.1'},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True), \
                    patch('orchestrator.retrieval.search_and_fetch') as search:
                self.assertFalse(candidate_public_search_configured())
                self.assertEqual(candidate_public_search(QUERY, raw_prompt=QUERY)['status'], 'search_unavailable')
                search.assert_not_called()

    def test_original_prompt_screened_before_truncated_or_rewritten_query(self):
        private = base64.b64encode(b'my private file').decode()
        for prompt in ('Search the web for my private project', 'Search the web for %6d%79 files',
                       'Search the web for ' + private):
            with self.subTest(prompt=prompt), patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1'}, clear=True), \
                    patch('orchestrator.retrieval.search_and_fetch') as search:
                self.assertEqual(candidate_public_search(QUERY, raw_prompt=prompt)['status'], 'search_unavailable')
                search.assert_not_called()

    def test_unverified_empty_malformed_or_insecure_results_fail_closed(self):
        for item in (None, dict(SOURCE, url='http://example.org'), dict(SOURCE, url='https://127.0.0.1'),
                     dict(SOURCE, source_name='fake'), dict(SOURCE, title=None), dict(SOURCE, excerpt='  '),
                     dict(SOURCE, retrieved_at='invalid')):
            with self.subTest(item=item), patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1'}, clear=True), \
                    patch('orchestrator.retrieval.search_and_fetch', return_value={'status': 'ok', 'results': [item]}):
                self.assertEqual(candidate_public_search(QUERY, raw_prompt=QUERY)['status'], 'search_unavailable')

    def test_verified_wikidata_anchor_and_public_https_searxng(self):
        result = {'status': 'ok', 'results': [dict(SOURCE, url='https://www.wikidata.org/wiki/Q1#P169')]}
        env = {'ASSISTANT_WEB_SEARCH': '1', 'WEB_SEARCH_PROVIDER': 'searxng', 'SEARXNG_BASE_URL': 'https://example.org/search'}
        with patch.dict(os.environ, env, clear=True), \
                patch('orchestrator.retrieval.search_and_fetch', return_value=result):
            self.assertTrue(candidate_public_search_configured())
            self.assertEqual(candidate_public_search(QUERY, raw_prompt=QUERY), result)

    def test_budget_timeout_preserved_without_results(self):
        result = {'status': 'search_unavailable', 'results': [], 'search_reason': 'deadline'}
        with patch.dict(os.environ, {'ASSISTANT_WEB_SEARCH': '1'}, clear=True), \
                patch('orchestrator.retrieval.search_and_fetch', return_value=result):
            self.assertTrue(candidate_public_search_configured())
            self.assertEqual(candidate_public_search(QUERY, raw_prompt=QUERY), result)


if __name__ == '__main__':
    unittest.main()
