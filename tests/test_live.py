"""Tests against the real Bright Data API. Run with `pytest -m live` and `BRIGHTDATA_API_KEY` set.

They use your zones when `BRIGHTDATA_SERP_ZONE` and `BRIGHTDATA_UNLOCKER_ZONE` are set, and otherwise
create the default zones. `test_run_scraper` collects one Amazon product, which is billed as one record.
"""

from __future__ import annotations

import pytest

from pydantic_ai_brightdata import BrightDataToolset, HttpBrightDataClient

from .conftest import LIVE_ENV, text_of

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not (LIVE_ENV['BRIGHTDATA_API_KEY'] or LIVE_ENV['BRIGHTDATA_API_TOKEN']), reason='no key'),
]


def live_toolset(**options: object) -> BrightDataToolset[None]:
    client = HttpBrightDataClient(
        api_key=LIVE_ENV['BRIGHTDATA_API_KEY'] or LIVE_ENV['BRIGHTDATA_API_TOKEN'],
        serp_zone=LIVE_ENV['BRIGHTDATA_SERP_ZONE'] or None,
        unlocker_zone=LIVE_ENV['BRIGHTDATA_UNLOCKER_ZONE'] or None,
    )
    return BrightDataToolset[None](client=client, **options)  # pyright: ignore[reportArgumentType]


async def test_google_search() -> None:
    result = await live_toolset(fallback_engine=False).web_search('pydantic ai agent framework')
    sources = result.metadata['sources']
    assert len(sources) >= 3, text_of(result)
    readable = [s for s in sources if 'google.com/goto' not in s['url']]
    assert len(readable) >= 3, text_of(result)


async def test_bing_search_with_country() -> None:
    result = await live_toolset(engine='bing', fallback_engine=False).web_search('weather berlin', country='de')
    assert result.metadata['engine'] == 'bing'
    assert result.metadata['sources'], text_of(result)


async def test_include_domains() -> None:
    result = await live_toolset(include_domains=['python.org']).web_search('asyncio task groups')
    assert result.metadata['sources'], text_of(result)
    assert all('python.org' in s['url'] or 'google.com/goto' in s['url'] for s in result.metadata['sources'])


async def test_get_page_and_continue() -> None:
    tools = live_toolset(max_page_chars=2000)
    first = await tools.get_page('https://en.wikipedia.org/wiki/Web_scraping')
    assert '<web_page url=' in text_of(first)
    assert 'The page continues' in text_of(first)
    start = int(text_of(first).rsplit('start=', 1)[1].rstrip('.'))
    second = await tools.get_page('https://en.wikipedia.org/wiki/Web_scraping', start=start)
    assert f'Characters {start:,} to' in text_of(second)


async def test_get_page_missing_domain() -> None:
    from pydantic_ai.exceptions import ModelRetry

    with pytest.raises(ModelRetry):
        await live_toolset().get_page('https://this-domain-does-not-exist-4h2k9.com/')


async def test_find_and_describe_scraper() -> None:
    tools = live_toolset()
    found = text_of(await tools.find_scrapers('amazon products'))
    assert 'gd_l7q7dkf244hwjntr0' in found
    details = text_of(await tools.get_scraper_details('gd_l7q7dkf244hwjntr0'))
    assert 'Input fields:' in details
    assert 'url' in details


async def test_run_scraper() -> None:
    result = await live_toolset(scraper_wait_seconds=240).run_scraper(
        'gd_l7q7dkf244hwjntr0', [{'url': 'https://www.amazon.com/dp/B0DB69CZGL'}]
    )
    if result.metadata['status'] == 'running':
        pytest.skip(f'still running: {result.metadata["snapshot_id"]}')
    assert result.metadata['records'], text_of(result)
    assert '<scraper_records' in text_of(result)
