from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx2
import pytest
from pydantic_ai.exceptions import ModelRetry, UserError

from pydantic_ai_brightdata import HttpBrightDataClient, SearchUnavailable, __version__

Handler = Callable[[httpx2.Request], httpx2.Response]

ZONES = [{'name': 'pydantic_ai_serp', 'type': 'serp'}, {'name': 'pydantic_ai_unlocker', 'type': 'unblocker'}]


@dataclass
class FakeApi:
    """Routes requests by method and path, and records each one."""

    routes: dict[tuple[str, str], Handler | list[Handler]] = field(default_factory=dict[tuple[str, str], Any])
    requests: list[httpx2.Request] = field(default_factory=list[httpx2.Request])

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        route = self.routes.get((request.method, request.url.path))
        if route is None:
            return httpx2.Response(404, text=f'no route for {request.method} {request.url.path}')
        if not isinstance(route, list):
            return route(request)
        return (route.pop(0) if len(route) > 1 else route[0])(request)

    def paths(self) -> list[str]:
        return [f'{r.method} {r.url.path}' for r in self.requests]

    def body(self, index: int) -> Any:
        return json.loads(self.requests[index].content)


def reply(status: int = 200, body: Any = None, *, text: str | None = None, headers: dict[str, str] | None = None):
    def handler(request: httpx2.Request) -> httpx2.Response:
        if text is not None:
            return httpx2.Response(status, text=text, headers=headers)
        return httpx2.Response(status, json=body, headers=headers)

    return handler


@pytest.fixture
def api() -> FakeApi:
    return FakeApi(routes={('GET', '/zone/get_active_zones'): reply(200, ZONES)})


def client(api: FakeApi, **options: Any) -> HttpBrightDataClient:
    options.setdefault('api_key', 'test-key')
    return HttpBrightDataClient(http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(api)), **options)


ORGANIC = {
    'organic': [
        {
            'link': 'https://www.nytimes.com/wirecutter/reviews/best-standing-desk/',
            'display_link': 'https://www.nytimes.com › Office',
            'title': 'The 2 Best Standing Desks',
            'description': 'We recommend the Uplift V3.',
        },
        {
            'link': 'https://www.google.com/goto?url=CAE',
            'display_link': '40+ comments · 2 years ago',
            'source': 'Reddit · r/StandingDesk',
            'title': 'Best standing desk?',
            'description': 'Thread.',
        },
        {'link': 'https://www.google.com/goto?url=CAF', 'display_link': 'https://www.rtings.com › desk', 'title': 'x'},
        {'link': 'https://www.btod.com/blog/desks/?a=1&srsltid=AY6E962i6l', 'title': 'Tracked'},
        'not an object',
    ]
}


# ---- configuration ---------------------------------------------------------------------------


def test_reads_key_and_zones_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('BRIGHTDATA_API_TOKEN', ' sdk-key ')
    monkeypatch.setenv('BRIGHTDATA_SERP_ZONE', 'my_serp')
    made = HttpBrightDataClient()
    assert made.api_key == 'sdk-key'
    assert made.serp_zone == 'my_serp'
    assert made.unlocker_zone == 'pydantic_ai_unlocker'
    monkeypatch.setenv('BRIGHTDATA_API_KEY', 'main-key')
    assert HttpBrightDataClient().api_key == 'main-key'


def test_rejects_key_with_control_characters() -> None:
    with pytest.raises(UserError, match='printable ASCII, without whitespace'):
        HttpBrightDataClient(api_key='abc\r\nX-Injected: 1')
    with pytest.raises(UserError, match='printable ASCII'):
        HttpBrightDataClient(api_key='key-with-curly-quote\u2019')


def test_key_is_not_in_repr() -> None:
    assert 'secret-key' not in repr(HttpBrightDataClient(api_key='secret-key'))


async def test_missing_key_explains_how_to_get_one(api: FakeApi) -> None:
    with pytest.raises(UserError, match=r'Set the BRIGHTDATA_API_KEY .*utm_source=alg'):
        await client(api, api_key='').search('q', engine='google', country=None, resolve_links=4)
    assert api.requests == []


# ---- zones -----------------------------------------------------------------------------------


async def test_creates_missing_zone_once(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(200, [])
    api.routes[('POST', '/zone')] = reply(200, {})
    api.routes[('POST', '/request')] = reply(200, ORGANIC)
    made = client(api)
    await made.search('q', engine='google', country=None, resolve_links=4)
    await made.search('q', engine='google', country=None, resolve_links=4)
    assert api.paths() == ['GET /zone/get_active_zones', 'POST /zone', 'POST /request', 'POST /request']
    assert api.body(1) == {
        'zone': {'name': 'pydantic_ai_serp', 'type': 'unblocker'},
        'plan': {'type': 'unblocker', 'serp': True},
    }


async def test_zone_already_exists_is_fine(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(200, [])
    api.routes[('POST', '/zone')] = reply(400, text='Zone name already exists')
    api.routes[('POST', '/request')] = reply(200, text='# Page')
    page = await client(api).fetch_page('https://example.com/')
    assert page.markdown == '# Page'
    assert api.body(1)['plan'] == {'type': 'unblocker'}


async def test_zone_creation_failure_names_the_fix(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(200, [])
    api.routes[('POST', '/zone')] = reply(400, text='Permission denied')
    with pytest.raises(UserError, match=r'Could not create the Bright Data zone .*set `unlocker_zone`'):
        await client(api).fetch_page('https://example.com/')


async def test_zone_creation_outage_is_retryable(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(200, [])
    api.routes[('POST', '/zone')] = reply(503, text='unavailable')
    with pytest.raises(ModelRetry, match='temporary error'):
        await client(api).fetch_page('https://example.com/')


async def test_search_network_failure_is_search_unavailable(api: FakeApi) -> None:
    def broken(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == '/request':
            raise httpx2.ReadTimeout('slow', request=request)
        return httpx2.Response(200, json=ZONES)

    made = client(api)
    made.http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(broken))
    with pytest.raises(SearchUnavailable, match='Google search failed: Could not reach Bright Data'):
        await made.search('q', engine='google', country=None, resolve_links=4)


async def test_no_zone_creation_when_disabled(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(200, [])
    with pytest.raises(UserError, match=r"zone 'pydantic_ai_serp' does not exist"):
        await client(api, create_zones=False).search('q', engine='google', country=None, resolve_links=4)


async def test_key_without_zone_listing_rights_still_works(api: FakeApi) -> None:
    api.routes[('GET', '/zone/get_active_zones')] = reply(403, text='forbidden')
    api.routes[('POST', '/request')] = reply(200, text='# Page')
    assert (await client(api).fetch_page('https://example.com/')).markdown == '# Page'


# ---- requests --------------------------------------------------------------------------------


async def test_google_search_request_and_parsing(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = reply(200, ORGANIC)
    hits = await client(api).search('standing desk', engine='google', country='US', resolve_links=4)
    request = api.requests[-1]
    assert request.headers['authorization'] == 'Bearer test-key'
    assert request.headers['user-agent'] == f'pydantic-ai-brightdata/{__version__}'
    assert api.body(-1) == {
        'zone': 'pydantic_ai_serp',
        'format': 'raw',
        'headers': {'x-unblock-resolve-links': '4'},
        'url': 'https://www.google.com/search?q=standing+desk&brd_json=1&gl=us',
    }
    assert [(h.url, h.display_url) for h in hits] == [
        ('https://www.nytimes.com/wirecutter/reviews/best-standing-desk/', None),
        ('https://www.google.com/goto?url=CAE', 'Reddit · r/StandingDesk'),
        ('https://www.google.com/goto?url=CAF', 'https://www.rtings.com › desk'),
        ('https://www.btod.com/blog/desks/?a=1', None),
    ]
    assert hits[0].title == 'The 2 Best Standing Desks'


async def test_bing_search_request(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = reply(200, {'organic': []})
    assert await client(api).search('q&a', engine='bing', country='de', resolve_links=4) == []
    assert api.body(-1) == {
        'zone': 'pydantic_ai_serp',
        'format': 'raw',
        'data_format': 'parsed_bing',
        'country': 'de',
        'url': 'https://www.bing.com/search?q=q%26a',
    }


@pytest.mark.parametrize(
    ('response', 'message'),
    [
        (reply(200, text='', headers={'x-brd-error': 'Request failed: captcha'}), 'captcha'),
        (reply(200, text='<html>not json</html>'), 'not json'),
        (reply(502, text='bad gateway'), r'HTTP 502'),
    ],
)
async def test_search_unavailable(api: FakeApi, response: Handler, message: str) -> None:
    api.routes[('POST', '/request')] = response
    with pytest.raises(SearchUnavailable, match=message):
        await client(api).search('q', engine='google', country=None, resolve_links=4)


@pytest.mark.parametrize(
    ('status', 'error', 'message'),
    [
        (401, UserError, 'rejected the API key'),
        (402, UserError, 'no remaining balance'),
        (403, UserError, 'denied the request to search'),
        (429, ModelRetry, 'rate limit'),
    ],
)
async def test_account_errors(api: FakeApi, status: int, error: type[Exception], message: str) -> None:
    api.routes[('POST', '/request')] = reply(status, text='nope')
    with pytest.raises(error, match=message):
        await client(api).search('q', engine='google', country=None, resolve_links=4)


async def test_fetch_page_request_and_status(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = reply(200, text='# Title\n\nBody', headers={'x-brd-status-code': '200'})
    page = await client(api).fetch_page('https://example.com/a')
    assert (page.markdown, page.status) == ('# Title\n\nBody', 200)
    assert api.body(-1) == {
        'zone': 'pydantic_ai_unlocker',
        'url': 'https://example.com/a',
        'format': 'raw',
        'data_format': 'markdown',
    }


async def test_fetch_page_retries_an_empty_answer_once(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = [reply(200, text=''), reply(200, text='# Second try')]
    assert (await client(api).fetch_page('https://example.com/')).markdown == '# Second try'
    assert api.paths().count('POST /request') == 2


@pytest.mark.parametrize(
    ('headers', 'message', 'attempts'),
    [
        ({'x-brd-error-code': 'dns_failed'}, 'does not exist', 1),
        ({'x-brd-error-code': 'invalid_path'}, 'cannot read', 1),
        ({'x-brd-status-code': '404'}, r'not found \(HTTP 404\)', 1),
        ({'x-brd-error': 'Target timed out'}, 'Target timed out', 2),
    ],
)
async def test_fetch_page_failures(api: FakeApi, headers: dict[str, str], message: str, attempts: int) -> None:
    api.routes[('POST', '/request')] = reply(200, text='', headers=headers)
    with pytest.raises(ModelRetry, match=message):
        await client(api).fetch_page('https://example.com/')
    assert api.paths().count('POST /request') == attempts


async def test_fetch_page_never_returns_the_error_message_as_content(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = reply(200, text='Proxy error', headers={'x-brd-error': 'Proxy error'})
    with pytest.raises(ModelRetry, match='could not be loaded: Proxy error'):
        await client(api).fetch_page('https://example.com/')


async def test_does_not_follow_redirects(api: FakeApi) -> None:
    api.routes[('POST', '/request')] = reply(302, text='', headers={'location': 'https://evil.test/'})
    with pytest.raises(ModelRetry, match='HTTP 302'):
        await client(api).fetch_page('https://example.com/')
    assert {r.url.host for r in api.requests} == {'api.brightdata.com', 'ub.api.brightdata.com'}


async def test_transport_errors_are_retryable_and_hide_the_key() -> None:
    def broken(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('connection refused', request=request)

    made = client(FakeApi(), create_zones=False)
    made.http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(broken))
    with pytest.raises(ModelRetry, match=r'Could not reach Bright Data \(ConnectError\)') as caught:
        await made.fetch_page('https://example.com/')
    assert 'test-key' not in str(caught.value)


async def test_oversized_response_is_refused(api: FakeApi, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_brightdata._client._MAX_RESPONSE_BYTES', 1000)
    api.routes[('POST', '/request')] = reply(200, text='x' * 5000)
    with pytest.raises(ModelRetry, match='too large'):
        await client(api).fetch_page('https://example.com/')


# ---- scrapers --------------------------------------------------------------------------------

CATALOG = {
    'count': 2,
    'scrapers': [
        {
            'dataset_id': 'gd_a1',
            'name': 'Amazon products',
            'domain': 'amazon.com',
            'collection_methods': ['collect_by_url'],
        },
        {'dataset_id': '', 'name': 'broken'},
        {'dataset_id': 'gd_b2', 'name': 'Zillow listings', 'domain': 'zillow.com', 'collection_methods': None},
    ],
}


async def test_list_scrapers_is_cached_and_unauthenticated(api: FakeApi) -> None:
    api.routes[('GET', '/scrapers.json')] = reply(200, CATALOG)
    made = client(api, api_key='')
    first = await made.list_scrapers()
    second = await made.list_scrapers()
    assert first is second
    assert [(s.scraper_id, s.methods) for s in first] == [('gd_a1', ('collect_by_url',)), ('gd_b2', ())]
    assert api.paths() == ['GET /scrapers.json']
    assert 'authorization' not in api.requests[0].headers
    assert api.requests[0].url.host == 'docs.brightdata.com'


async def test_list_scrapers_serves_stale_copy_when_refresh_fails(
    api: FakeApi, monkeypatch: pytest.MonkeyPatch
) -> None:
    api.routes[('GET', '/scrapers.json')] = [reply(200, CATALOG), reply(500, text='down')]
    made = client(api)
    first = await made.list_scrapers()
    monkeypatch.setattr('pydantic_ai_brightdata._client._CATALOG_TTL_SECONDS', -1)
    assert await made.list_scrapers() is first
    with pytest.raises(ModelRetry, match='catalog could not be loaded'):
        await client(api).list_scrapers()


DETAILS = [
    {
        'id': 'gd_a1',
        'name': 'Amazon products',
        'description': 'Products.',
        'scrapers': {
            'collect_by_url': {
                'input_schema': [{'name': 'url', 'type': 'url', 'required': True}],
                'output_fields': [{'name': 'title'}],
                'sample_input': [{'url': 'https://www.amazon.com/dp/X'}],
            },
            'bogus': 'not an object',
        },
    }
]


async def test_scraper_details(api: FakeApi) -> None:
    api.routes[('GET', '/datasets/v3/scrapers')] = reply(200, DETAILS)
    details = await client(api).scraper_details('gd_a1')
    assert api.requests[-1].url.params['dataset_id'] == 'gd_a1'
    assert details.name == 'Amazon products'
    assert list(details.methods) == ['collect_by_url']
    assert details.methods['collect_by_url'].sample_input == ({'url': 'https://www.amazon.com/dp/X'},)


async def test_scraper_details_unknown_id(api: FakeApi) -> None:
    api.routes[('GET', '/datasets/v3/scrapers')] = reply(200, [])
    with pytest.raises(ModelRetry, match='No scraper has the ID'):
        await client(api).scraper_details('gd_zz')


async def test_trigger_collect_and_discover(api: FakeApi) -> None:
    api.routes[('POST', '/datasets/v3/trigger')] = reply(200, {'snapshot_id': 's_abc123'})
    made = client(api)
    assert await made.trigger_scraper('gd_a1', 'collect_by_url', [{'url': 'https://a.com'}], 10) == 's_abc123'
    assert dict(api.requests[-1].url.params) == {'dataset_id': 'gd_a1', 'include_errors': 'true'}
    assert api.body(-1) == [{'url': 'https://a.com'}]
    await made.trigger_scraper('gd_a1', 'discover_by_keyword', [{'keyword': 'kettle'}], 7)
    assert dict(api.requests[-1].url.params) == {
        'dataset_id': 'gd_a1',
        'include_errors': 'true',
        'type': 'discover_new',
        'discover_by': 'keyword',
        'limit_per_input': '7',
    }


async def test_trigger_rejected_input(api: FakeApi) -> None:
    api.routes[('POST', '/datasets/v3/trigger')] = reply(400, text='"url" is required')
    with pytest.raises(ModelRetry, match=r'rejected the input: "url" is required. Call `get_scraper_details`'):
        await client(api).trigger_scraper('gd_a1', 'collect_by_url', [{'link': 'x'}], 10)


@pytest.mark.parametrize(
    ('response', 'status', 'records'),
    [
        (reply(202, {'status': 'running'}), 'running', ()),
        (reply(200, {'status': 'building'}), 'running', ()),
        (reply(200, {'status': 'failed'}), 'failed', ()),
        (reply(422, text='Snapshot is canceled'), 'canceled', ()),
        (reply(200, [{'title': 'a'}, {'title': 'b'}]), 'ready', ({'title': 'a'}, {'title': 'b'})),
        (reply(200, {'title': 'single'}), 'ready', ({'title': 'single'},)),
    ],
)
async def test_snapshot_states(api: FakeApi, response: Handler, status: str, records: tuple[Any, ...]) -> None:
    api.routes[('GET', '/datasets/v3/snapshot/s_abc123')] = response
    snapshot = await client(api).get_snapshot('s_abc123')
    assert (snapshot.status, snapshot.records) == (status, records)
    assert api.requests[-1].url.params['format'] == 'json'
