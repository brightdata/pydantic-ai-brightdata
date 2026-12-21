from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from pydantic_ai.messages import ToolReturn

from pydantic_ai_brightdata import (
    Page,
    ScraperDetails,
    ScraperInfo,
    ScraperMethod,
    SearchEngine,
    SearchHit,
    Snapshot,
)

os.environ.setdefault('PYDANTIC_AI_NO_BANNER', '1')
os.environ.setdefault('PYDANTIC_AI_NO_VERSION_CHECK', '1')

LIVE_ENV = {
    name: os.environ.get(name, '')
    for name in ('BRIGHTDATA_API_KEY', 'BRIGHTDATA_API_TOKEN', 'BRIGHTDATA_SERP_ZONE', 'BRIGHTDATA_UNLOCKER_ZONE')
}
"""The Bright Data settings the live tests use, read before each offline test clears them."""

AMAZON_ID = 'gd_l7q7dkf244hwjntr0'

CATALOG = [
    ScraperInfo(AMAZON_ID, 'Amazon products', 'amazon.com', ('collect_by_url', 'discover_by_keyword')),
    ScraperInfo('gd_lyy3tktm25m4avu764', 'Amazon reviews', 'amazon.com', ('collect_by_url',)),
    ScraperInfo('gd_l1viktl72bvl7bjuj0', 'LinkedIn people profiles', 'linkedin.com', ('collect_by_url',)),
]

AMAZON_DETAILS = ScraperDetails(
    scraper_id=AMAZON_ID,
    name='Amazon products',
    description='Product title, price, rating and more.',
    methods={
        'collect_by_url': ScraperMethod(
            input_fields=({'name': 'url', 'type': 'url', 'required': True, 'description': 'Product page'},),
            output_fields=({'name': 'title'}, {'name': 'final_price'}, {'name': 'rating'}),
            sample_input=({'url': 'https://www.amazon.com/dp/B0DB69CZGL', 'zipcode': ''},),
        ),
        'discover_by_keyword': ScraperMethod(
            input_fields=({'name': 'keyword', 'type': 'text', 'required': True},),
            output_fields=({'name': 'title'},),
            sample_input=({'keyword': 'x-box'},),
        ),
    },
)


@dataclass
class FakeClient:
    """A `BrightDataClient` that answers from memory and records every call."""

    hits: dict[SearchEngine, list[SearchHit] | Exception] = field(default_factory=dict[SearchEngine, Any])
    pages: dict[str, Page | Exception] = field(default_factory=dict[str, Any])
    snapshots: list[Snapshot] = field(default_factory=list[Snapshot])
    trigger_error: Exception | None = None
    calls: list[tuple[str, Any]] = field(default_factory=list[tuple[str, Any]])

    def count(self, name: str) -> int:
        return sum(1 for called, _ in self.calls if called == name)

    async def search(
        self, query: str, *, engine: SearchEngine, country: str | None, resolve_links: int
    ) -> list[SearchHit]:
        self.calls.append(('search', {'query': query, 'engine': engine, 'country': country, 'resolve': resolve_links}))
        answer = self.hits.get(engine, [])
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def fetch_page(self, url: str) -> Page:
        self.calls.append(('fetch_page', url))
        page = self.pages.get(url)
        if page is None:
            return Page(url, f'# Page at {url}\n\nSome text.', 200)
        if isinstance(page, Exception):
            raise page
        return page

    async def list_scrapers(self) -> list[ScraperInfo]:
        self.calls.append(('list_scrapers', None))
        return CATALOG

    async def scraper_details(self, scraper_id: str) -> ScraperDetails:
        self.calls.append(('scraper_details', scraper_id))
        return AMAZON_DETAILS

    async def trigger_scraper(
        self, scraper_id: str, method: str, inputs: Sequence[Mapping[str, Any]], limit_per_input: int
    ) -> str:
        self.calls.append(('trigger_scraper', (scraper_id, method, list(inputs), limit_per_input)))
        if self.trigger_error is not None:
            raise self.trigger_error
        return 's_m1a2b3c4d5'

    async def get_snapshot(self, snapshot_id: str) -> Snapshot:
        self.calls.append(('get_snapshot', snapshot_id))
        if len(self.snapshots) > 1:
            return self.snapshots.pop(0)
        if self.snapshots:
            return self.snapshots[0]
        return Snapshot(snapshot_id, 'ready', ())


def text_of(result: ToolReturn[str]) -> str:
    """The text a tool returned to the model."""
    assert isinstance(result.return_value, str)
    return result.return_value


def hit(n: int, host: str = 'example.com') -> SearchHit:
    return SearchHit(f'Result {n}', f'https://{host}/page-{n}', f'About result {n}.')


@pytest.fixture
def fake() -> FakeClient:
    return FakeClient(hits={'google': [hit(1), hit(2)], 'bing': [hit(3)]})


@pytest.fixture(autouse=True)
def _no_env_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's real key out of offline tests; live tests read `LIVE_ENV`."""
    for name in LIVE_ENV:
        monkeypatch.delenv(name, raising=False)
