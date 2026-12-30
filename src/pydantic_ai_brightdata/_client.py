"""Client for the Bright Data APIs behind the capability: SERP API, Web Unlocker and Web Scraper API."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, cast
from urllib.parse import parse_qsl, quote_plus, urlencode, urlsplit, urlunsplit

import anyio
import httpx2
from pydantic_ai.exceptions import ModelRetry, UserError

from pydantic_ai_brightdata._version import __version__

SearchEngine = Literal['google', 'bing']
"""The search engines `web_search` can query."""

SnapshotStatus = Literal['ready', 'running', 'failed', 'canceled']
"""The state of a scraper run."""

API_KEY_ENV = 'BRIGHTDATA_API_KEY'
"""The environment variable the API key is read from."""
API_KEY_ENV_ALT = 'BRIGHTDATA_API_TOKEN'
"""The variable the Bright Data Python SDK uses, read when `BRIGHTDATA_API_KEY` is unset."""
SERP_ZONE_ENV = 'BRIGHTDATA_SERP_ZONE'
UNLOCKER_ZONE_ENV = 'BRIGHTDATA_UNLOCKER_ZONE'
DEFAULT_SERP_ZONE = 'pydantic_ai_serp'
DEFAULT_UNLOCKER_ZONE = 'pydantic_ai_unlocker'

MAX_RESOLVED_LINKS = 30
"""The most Google result positions Bright Data resolves to direct links (`x-unblock-resolve-links`)."""

_API_URL = 'https://api.brightdata.com'
# SERP API and Web Unlocker requests have their own host.
_REQUEST_URL = 'https://ub.api.brightdata.com/request'
_DOCS_URL = 'https://docs.brightdata.com'
_SIGNUP_URL = (
    'https://brightdata.com/cp/setting/users'
    '?utm_source=alg&utm_medium=referral&utm_campaign=oss-repos&utm_content=pydantic-ai-brightdata'
)
_USER_AGENT = f'pydantic-ai-brightdata/{__version__}'
_MAX_RESPONSE_BYTES = 20 * 1024 * 1024
_CATALOG_TTL_SECONDS = 24 * 60 * 60
_GOOGLE_REDIRECT = re.compile(r'^https?://(www\.)?google\.[a-z.]+/(goto|url)\?', re.IGNORECASE)


def is_google_redirect(url: str) -> bool:
    """Whether `url` is a Google redirect link, which opens in a browser but can't be read as a page."""
    return bool(_GOOGLE_REDIRECT.match(url))


@dataclass(frozen=True)
class SearchHit:
    """One organic search result."""

    title: str
    url: str
    description: str
    display_url: str | None = None
    """The address or site name the engine displays, set only when `url` is a Google redirect."""


@dataclass(frozen=True)
class Page:
    """A page read through Web Unlocker."""

    url: str
    markdown: str
    status: int | None = None
    """The HTTP status the site answered with, when Bright Data reports it."""


@dataclass(frozen=True)
class ScraperInfo:
    """A pre-built scraper from the Bright Data catalog."""

    scraper_id: str
    name: str
    domain: str
    methods: tuple[str, ...]


@dataclass(frozen=True)
class ScraperMethod:
    """How to call one collection method of a scraper."""

    input_fields: tuple[Mapping[str, Any], ...]
    output_fields: tuple[Mapping[str, Any], ...]
    sample_input: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True)
class ScraperDetails:
    """A scraper's description and collection methods."""

    scraper_id: str
    name: str
    description: str | None
    methods: Mapping[str, ScraperMethod]


@dataclass(frozen=True)
class Snapshot:
    """The state of a scraper run and, once it is ready, its records."""

    snapshot_id: str
    status: SnapshotStatus
    records: tuple[Mapping[str, Any], ...] = ()


class SearchUnavailable(ModelRetry):
    """The search engine returned no usable answer on this attempt, such as when it showed a CAPTCHA."""


class BrightDataClient(Protocol):
    """The Bright Data operations the toolset calls.

    `HttpBrightDataClient` implements them over the Bright Data API. Pass another object with
    these methods as `BrightData.client` to substitute a fake in tests or add your own caching.

    Methods raise `ModelRetry` for problems the model can work around, such as a page that
    could not be loaded, and `UserError` for configuration it can't fix, such as a rejected key.
    """

    async def search(
        self, query: str, *, engine: SearchEngine, country: str | None, resolve_links: int
    ) -> list[SearchHit]:
        """Run one search on one engine. Raises `SearchUnavailable` when the engine gives no answer."""
        ...  # pragma: no cover

    async def fetch_page(self, url: str) -> Page:
        """Read one page as Markdown."""
        ...  # pragma: no cover

    async def list_scrapers(self) -> list[ScraperInfo]:
        """The catalog of pre-built scrapers."""
        ...  # pragma: no cover

    async def scraper_details(self, scraper_id: str) -> ScraperDetails:
        """A scraper's collection methods with their input fields and sample inputs."""
        ...  # pragma: no cover

    async def trigger_scraper(
        self, scraper_id: str, method: str, inputs: Sequence[Mapping[str, Any]], limit_per_input: int
    ) -> str:
        """Start a scraper run and return its snapshot ID."""
        ...  # pragma: no cover

    async def get_snapshot(self, snapshot_id: str) -> Snapshot:
        """Check a scraper run, returning its records once ready."""
        ...  # pragma: no cover


@dataclass
class _Answer:
    status: int
    headers: httpx2.Headers
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode('utf-8', errors='replace').strip()

    def json(self) -> object:
        try:
            return json.loads(self.body)
        except (ValueError, RecursionError) as error:
            raise ModelRetry('Bright Data returned a malformed response. Try again.') from error


def _without_tracking(url: str) -> str:
    """`url` without the `srsltid` click-tracking parameter Google adds to some results."""
    if 'srsltid=' not in url:
        return url
    parts = urlsplit(url)
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != 'srsltid'])
    return urlunsplit(parts._replace(query=query))


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ''


def _list(value: object) -> list[object]:
    return cast('list[object]', value) if isinstance(value, list) else []


def _mapping(value: object) -> Mapping[str, Any] | None:
    return cast('Mapping[str, Any]', value) if isinstance(value, Mapping) else None


def _mapping_list(value: object) -> list[Mapping[str, Any]]:
    return [m for item in _list(value) if (m := _mapping(item)) is not None]


@dataclass
class HttpBrightDataClient:
    """The default `BrightDataClient`, talking to the Bright Data API over `httpx2`.

    On first use it checks that the SERP and Web Unlocker zones exist and creates any that are
    missing, which needs an API key with admin permissions. To use zones you already have, set
    `serp_zone` and `unlocker_zone`, or the `BRIGHTDATA_SERP_ZONE` and `BRIGHTDATA_UNLOCKER_ZONE`
    environment variables.
    """

    api_key: str | None = field(default=None, repr=False)
    """The Bright Data API key. Defaults to `BRIGHTDATA_API_KEY`, then `BRIGHTDATA_API_TOKEN`."""

    serp_zone: str | None = None
    """The SERP API zone for searches. Defaults to `BRIGHTDATA_SERP_ZONE`, then `pydantic_ai_serp`."""

    unlocker_zone: str | None = None
    """The Web Unlocker zone for page reads. Defaults to `BRIGHTDATA_UNLOCKER_ZONE`, then `pydantic_ai_unlocker`."""

    create_zones: bool = True
    """Create a missing zone on first use. When `False`, a missing zone is reported as a configuration error."""

    http_client: httpx2.AsyncClient | None = None
    """An `httpx2.AsyncClient` to send every request through, to reuse connections or set a proxy.

    It stays open; closing it is up to you. By default each request uses a new client.
    """

    _ready_zones: set[str] = field(default_factory=set[str], init=False, repr=False)
    _catalog: list[ScraperInfo] | None = field(default=None, init=False, repr=False)
    _catalog_loaded_at: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        key = (
            self.api_key if self.api_key is not None else os.environ.get(API_KEY_ENV) or os.environ.get(API_KEY_ENV_ALT)
        )
        key = (key or '').strip()
        # An HTTP library echoes a header value it can't send in its error, which would leak the key into logs.
        if not key.isascii() or any(char.isspace() or not char.isprintable() for char in key):
            raise UserError('The Bright Data API key must be printable ASCII, without whitespace.')
        self.api_key = key or None
        self.serp_zone = (self.serp_zone or os.environ.get(SERP_ZONE_ENV) or DEFAULT_SERP_ZONE).strip()
        self.unlocker_zone = (self.unlocker_zone or os.environ.get(UNLOCKER_ZONE_ENV) or DEFAULT_UNLOCKER_ZONE).strip()

    # ---- transport -------------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise UserError(
                f'Set the {API_KEY_ENV} environment variable, or pass `api_key`, to use Bright Data. '
                f'Create a key at {_SIGNUP_URL}'
            )
        return {'Authorization': f'Bearer {self.api_key}', 'User-Agent': _USER_AGENT}

    async def _send(
        self,
        method: str,
        url: str,
        *,
        payload: object = None,
        params: Mapping[str, str] | None = None,
        seconds: float = 60.0,
        authenticated: bool = True,
    ) -> _Answer:
        """Send one request and read its body, within `seconds` for the whole exchange."""
        headers = self._headers() if authenticated else {'User-Agent': _USER_AGENT}
        try:
            with anyio.fail_after(seconds):
                if self.http_client is not None:
                    return await self._exchange(self.http_client, method, url, payload, params, headers)
                async with httpx2.AsyncClient(timeout=seconds) as client:
                    return await self._exchange(client, method, url, payload, params, headers)
        except TimeoutError as error:
            raise ModelRetry(f'Bright Data did not answer within {seconds:.0f} seconds. Try again.') from error
        except httpx2.HTTPError as error:
            # The message names the failure, never the request headers.
            raise ModelRetry(f'Could not reach Bright Data ({type(error).__name__}). Try again.') from error

    @staticmethod
    async def _exchange(
        client: httpx2.AsyncClient,
        method: str,
        url: str,
        payload: object,
        params: Mapping[str, str] | None,
        headers: Mapping[str, str],
    ) -> _Answer:
        # Redirects are not followed, so the key never goes to another host.
        async with client.stream(
            method, url, json=payload, params=params, headers=headers, follow_redirects=False
        ) as response:
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body += chunk
                if len(body) > _MAX_RESPONSE_BYTES:
                    raise ModelRetry('The response was too large to read. Try a narrower request.')
            return _Answer(response.status_code, response.headers, bytes(body))

    @staticmethod
    def _account_error(answer: _Answer, action: str) -> None:
        """Raise for an answer that is an account or service problem, which the model can't fix."""
        detail = answer.text[:300]
        if answer.status == 401:
            raise UserError(f'Bright Data rejected the API key. Check {API_KEY_ENV}, or create a key at {_SIGNUP_URL}')
        if answer.status == 402:
            raise UserError('The Bright Data account has no remaining balance or free credits.')
        if answer.status == 403:
            raise UserError(f'Bright Data denied the request to {action}: {detail or "access denied"}')
        if answer.status == 429:
            raise ModelRetry('Bright Data rate limit reached. Wait a moment, then try again.')
        if answer.status >= 500:
            raise ModelRetry(f'Bright Data had a temporary error (HTTP {answer.status}). Try again.')

    # ---- zones -----------------------------------------------------------------------------

    async def _ensure_zone(self, name: str, *, serp: bool) -> None:
        """Make sure the zone exists, creating it when allowed. Remembers zones already checked."""
        if name in self._ready_zones:
            return
        answer = await self._send('GET', f'{_API_URL}/zone/get_active_zones', seconds=30)
        if answer.status == 403:
            # A key that may not list zones can still use one: let the request itself tell.
            self._ready_zones.add(name)
            return
        if answer.status != 200:
            self._account_error(answer, 'list zones')
            raise ModelRetry(f'Could not check the Bright Data zones (HTTP {answer.status}). Try again.')
        zones = {_text(zone.get('name')) for zone in _mapping_list(answer.json())}
        if name not in zones:
            await self._create_zone(name, serp=serp)
        self._ready_zones.add(name)

    async def _create_zone(self, name: str, *, serp: bool) -> None:
        setting = 'serp_zone' if serp else 'unlocker_zone'
        fix = f'Create it in the Bright Data control panel, or set `{setting}` to a zone you already have.'
        if not self.create_zones:
            raise UserError(f'The Bright Data zone {name!r} does not exist. {fix}')
        plan: dict[str, object] = {'type': 'unblocker', 'serp': True} if serp else {'type': 'unblocker'}
        answer = await self._send(
            'POST', f'{_API_URL}/zone', payload={'zone': {'name': name, 'type': 'unblocker'}, 'plan': plan}, seconds=30
        )
        if answer.status in (200, 201, 409) or re.search(r'already exists|duplicate', answer.text, re.IGNORECASE):
            return
        if answer.status in (401, 402, 429) or answer.status >= 500:
            self._account_error(answer, 'create a zone')
        raise UserError(
            f'Could not create the Bright Data zone {name!r} (HTTP {answer.status}: {answer.text[:200]}). {fix}'
        )

    # ---- search ----------------------------------------------------------------------------

    async def search(
        self, query: str, *, engine: SearchEngine, country: str | None, resolve_links: int
    ) -> list[SearchHit]:
        """Search Google or Bing through the SERP API and return the organic results."""
        assert self.serp_zone is not None
        await self._ensure_zone(self.serp_zone, serp=True)
        body: dict[str, object] = {'zone': self.serp_zone, 'format': 'raw'}
        if engine == 'google':
            url = f'https://www.google.com/search?q={quote_plus(query)}&brd_json=1'
            if country:
                url += f'&gl={country.lower()}'
            # Google hides most result addresses behind /goto redirects; this asks Bright Data to
            # resolve the top positions. Response time climbs steeply with the number.
            body['headers'] = {'x-unblock-resolve-links': str(resolve_links)}
            # Resolving more positions takes longer: about 6 seconds for 4, and 30 to 50 for 30.
            timeout = 30.0 + 2.0 * resolve_links
        else:
            url = f'https://www.bing.com/search?q={quote_plus(query)}'
            body['data_format'] = 'parsed_bing'
            if country:
                body['country'] = country.lower()
            # Country-targeted Bing searches route through local IPs and can take much longer.
            timeout = 90.0 if country else 60.0
        body['url'] = url
        try:
            answer = await self._send('POST', _REQUEST_URL, payload=body, seconds=timeout)
        except ModelRetry as error:
            # A timeout or network failure on one engine may not affect the other.
            raise SearchUnavailable(f'{engine.title()} search failed: {error.message}') from error
        if answer.status != 200:
            # A server error on one engine may not affect the other, so it is left to the engine fallback.
            if answer.status < 500:
                self._account_error(answer, 'search')
            raise SearchUnavailable(f'{engine.title()} search failed (HTTP {answer.status}).')
        try:
            data = json.loads(answer.body) if answer.body.strip() else None
        except (ValueError, RecursionError):
            data = None
        data = _mapping(data)
        if data is None:
            reason = answer.headers.get('x-brd-error') or answer.text[:200] or 'no results returned'
            raise SearchUnavailable(f'{engine.title()} did not return results: {reason}')
        hits: list[SearchHit] = []
        for entry in _mapping_list(data.get('organic')):
            link = _text(entry.get('link'))
            display: str | None = None
            if is_google_redirect(link):
                shown = _text(entry.get('display_link'))
                # Forum results show a comment count where the address would be: name the site instead.
                display = (
                    shown if shown.startswith('http') else _text(entry.get('source')) or 'address hidden by Google'
                )
            else:
                link = _without_tracking(link)
            hits.append(SearchHit(_text(entry.get('title')), link, _text(entry.get('description')), display))
        return hits

    # ---- pages -----------------------------------------------------------------------------

    async def fetch_page(self, url: str) -> Page:
        """Read a page as Markdown through Web Unlocker, retrying once when an attempt comes back empty."""
        assert self.unlocker_zone is not None
        await self._ensure_zone(self.unlocker_zone, serp=False)
        payload = {'zone': self.unlocker_zone, 'url': url, 'format': 'raw', 'data_format': 'markdown'}
        deadline = time.monotonic() + 120
        answer: _Answer | None = None
        for _ in range(2):
            remaining = deadline - time.monotonic()
            if answer is not None and remaining < 10:
                break
            answer = await self._send('POST', _REQUEST_URL, payload=payload, seconds=max(remaining, 10))
            if answer.status != 200:
                self._account_error(answer, 'read the page')
                raise ModelRetry(f'Bright Data could not read {url} (HTTP {answer.status}).')
            code = answer.headers.get('x-brd-error-code', '')
            target = _int(answer.headers.get('x-brd-status-code'))
            if answer.text or code in ('dns_failed', 'invalid_path') or target in (404, 410):
                break
        assert answer is not None
        return self._page_from(url, answer)

    @staticmethod
    def _page_from(url: str, answer: _Answer) -> Page:
        code = answer.headers.get('x-brd-error-code', '')
        message = answer.headers.get('x-brd-error', '')
        target = _int(answer.headers.get('x-brd-status-code'))
        markdown = answer.text
        if code == 'dns_failed' or re.search(r'resolve host', message, re.IGNORECASE):
            raise ModelRetry(f'The site in {url} does not exist (its domain does not resolve). Check the URL.')
        if code == 'invalid_path':
            raise ModelRetry(f'Bright Data cannot read {url}. Try another source.')
        if target in (404, 410):
            raise ModelRetry(f'{url} was not found (HTTP {target}). Check the URL or try another page.')
        # Some failures repeat Bright Data's error message as the body: never pass that off as the page.
        if not markdown or (message and markdown == message):
            reason = message or (f'HTTP {target}' if target else 'no content returned')
            raise ModelRetry(f'{url} could not be loaded: {reason}. Try again later or use another source.')
        return Page(url=url, markdown=markdown, status=target)

    # ---- scrapers --------------------------------------------------------------------------

    async def list_scrapers(self) -> list[ScraperInfo]:
        """The scraper catalog from the Bright Data docs, cached for a day; a stale copy is served if a refresh fails."""
        now = time.monotonic()
        if self._catalog is not None and now - self._catalog_loaded_at < _CATALOG_TTL_SECONDS:
            return self._catalog
        try:
            answer = await self._send('GET', f'{_DOCS_URL}/scrapers.json', seconds=30, authenticated=False)
            data = _mapping(answer.json()) if answer.status == 200 else None
            entries = _mapping_list(data.get('scrapers')) if data is not None else []
            if not entries:
                raise ModelRetry(f'The scraper catalog could not be loaded (HTTP {answer.status}). Try again.')
        except ModelRetry:
            if self._catalog is not None:
                return self._catalog
            raise
        self._catalog = [
            ScraperInfo(
                scraper_id=_text(entry.get('dataset_id')),
                name=_text(entry.get('name')),
                domain=_text(entry.get('domain')),
                methods=tuple(m for m in _list(entry.get('collection_methods')) if isinstance(m, str)),
            )
            for entry in entries
            if _text(entry.get('dataset_id'))
        ]
        self._catalog_loaded_at = now
        return self._catalog

    async def scraper_details(self, scraper_id: str) -> ScraperDetails:
        """A scraper's methods with their input fields, sample input and main output fields."""
        answer = await self._send(
            'GET', f'{_API_URL}/datasets/v3/scrapers', params={'dataset_id': scraper_id}, seconds=30
        )
        if answer.status == 404:
            raise ModelRetry(f'No scraper has the ID {scraper_id!r}. Call `find_scrapers` to find the right one.')
        if answer.status != 200:
            self._account_error(answer, 'read scraper details')
            raise ModelRetry(f'Could not load the scraper details (HTTP {answer.status}). Try again.')
        data = answer.json()
        single = _mapping(data)
        candidates = [single] if single is not None else _mapping_list(data)
        found = next((d for d in candidates if d.get('id') == scraper_id), None)
        methods = _mapping(found.get('scrapers')) if found is not None else None
        if found is None or methods is None:
            raise ModelRetry(f'No scraper has the ID {scraper_id!r}. Call `find_scrapers` to find the right one.')
        parsed: dict[str, ScraperMethod] = {}
        for name, raw in methods.items():
            if (spec := _mapping(raw)) is not None:
                parsed[name] = ScraperMethod(
                    input_fields=tuple(_mapping_list(spec.get('input_schema'))),
                    output_fields=tuple(_mapping_list(spec.get('output_fields'))),
                    sample_input=tuple(_mapping_list(spec.get('sample_input'))),
                )
        return ScraperDetails(
            scraper_id=scraper_id,
            name=_text(found.get('name')),
            description=_text(found.get('description')) or None,
            methods=parsed,
        )

    async def trigger_scraper(
        self, scraper_id: str, method: str, inputs: Sequence[Mapping[str, Any]], limit_per_input: int
    ) -> str:
        """Start a scraper run with `POST /datasets/v3/trigger` and return its snapshot ID."""
        params = {'dataset_id': scraper_id, 'include_errors': 'true'}
        if method.startswith('discover_by_'):
            params |= {
                'type': 'discover_new',
                'discover_by': method.removeprefix('discover_by_'),
                'limit_per_input': str(limit_per_input),
            }
        answer = await self._send(
            'POST', f'{_API_URL}/datasets/v3/trigger', params=params, payload=list(inputs), seconds=60
        )
        if answer.status == 404:
            raise ModelRetry(f'No scraper has the ID {scraper_id!r}. Call `find_scrapers` to find the right one.')
        if answer.status == 400:
            raise ModelRetry(
                f'The scraper rejected the input: {answer.text[:300]}. Call `get_scraper_details` for the fields it '
                'needs, then try again.'
            )
        if answer.status != 200:
            self._account_error(answer, 'start the scraper')
            raise ModelRetry(f'The scraper could not be started (HTTP {answer.status}). Try again.')
        data = _mapping(answer.json())
        snapshot_id = _text(data.get('snapshot_id')) if data is not None else ''
        if not snapshot_id:
            raise ModelRetry('Bright Data accepted the run but returned no snapshot ID. Try again.')
        return snapshot_id

    async def get_snapshot(self, snapshot_id: str) -> Snapshot:
        """Check a run with `GET /datasets/v3/snapshot/{id}` and return its records once ready."""
        answer = await self._send(
            'GET', f'{_API_URL}/datasets/v3/snapshot/{quote_plus(snapshot_id)}', params={'format': 'json'}, seconds=60
        )
        if answer.status == 404:
            raise ModelRetry(f'No scraper run has the snapshot ID {snapshot_id!r}. Use the ID `run_scraper` returned.')
        if answer.status == 422 and 'cancel' in answer.text.lower():
            return Snapshot(snapshot_id, 'canceled')
        if answer.status == 202:
            return Snapshot(snapshot_id, 'running')
        if answer.status != 200:
            self._account_error(answer, 'read the scraper results')
            raise ModelRetry(f'Could not read the scraper results (HTTP {answer.status}). Try again.')
        raw = answer.json()
        data = _mapping(raw)
        if data is not None:
            status = _text(data.get('status'))
            if status in ('starting', 'running', 'building'):
                return Snapshot(snapshot_id, 'running')
            if status == 'failed':
                return Snapshot(snapshot_id, 'failed')
            return Snapshot(snapshot_id, 'ready', (data,))
        return Snapshot(snapshot_id, 'ready', tuple(_mapping_list(raw)))


def _int(value: str | None) -> int | None:
    try:
        return int(value) if value else None
    except ValueError:
        return None
