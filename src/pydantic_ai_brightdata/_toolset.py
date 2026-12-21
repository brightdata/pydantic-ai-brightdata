"""The Bright Data toolset: web search, page reads and pre-built scrapers for structured data."""

from __future__ import annotations

import json
import re
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, TypedDict, TypeVar

import anyio
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.framing import register_tag, wrap
from pydantic_ai.messages import ToolReturn
from pydantic_ai.native_tools import WebSearchTool
from pydantic_ai.tools import AgentDepsT, RunContext, ToolAnnotations, ToolDefinition
from pydantic_ai.toolsets import FunctionToolset

from pydantic_ai_brightdata._client import (
    MAX_RESOLVED_LINKS,
    BrightDataClient,
    HttpBrightDataClient,
    ScraperDetails,
    ScraperInfo,
    ScraperMethod,
    SearchEngine,
    SearchHit,
    SearchUnavailable,
    Snapshot,
    is_google_redirect,
)
from pydantic_ai_brightdata._text import (
    clip,
    host_of,
    in_domains,
    is_private_host,
    normalize_domain,
    one_line,
    positive_int,
)

WEB_PAGE_TAG = register_tag('web_page')
"""The frame around page text, so text in the page can't pass itself off as the tool's own output."""
SCRAPER_RECORDS_TAG = register_tag('scraper_records')
"""The frame around scraper records."""

MAX_SEARCH_RESULTS = 20
MAX_SCRAPER_INPUTS = 100
_MAX_TITLE_CHARS = 300
_MAX_DESCRIPTION_CHARS = 600
_PAGE_CACHE_SIZE = 8
_POLL_SECONDS = 3.0
_COUNTRY = re.compile(r'^[a-z]{2}$')
_SCRAPER_ID = re.compile(r'^gd_[a-z0-9]+$')
_SNAPSHOT_ID = re.compile(r'^[A-Za-z0-9_-]{4,100}$')
_METHOD = re.compile(r'^[a-z][a-z0-9_]{1,60}$')
_ENGINE_NAMES: dict[SearchEngine, str] = {'google': 'Google', 'bing': 'Bing'}
_PAGE_CACHE_SECONDS = 300
_MIN_CHARS = 500

T = TypeVar('T')


class Source(TypedDict):
    """One source behind a tool result, carried in `ToolReturn.metadata['sources']` for citations."""

    url: str
    title: str | None


@dataclass
class RetryRequest:
    """A `ModelRetry` raised inside a durable operation, returned as the operation's result so it can be recorded."""

    message: str


ToolResult = ToolReturn[str] | RetryRequest


@dataclass(frozen=True)
class BrightDataOperations:
    """The durable operations a `BrightData` capability runs each tool's Bright Data requests through."""

    web_search: Callable[[str, str | None], Awaitable[ToolResult]]
    get_page: Callable[[str, int], Awaitable[ToolResult]]
    find_scrapers: Callable[[str], Awaitable[ToolResult]]
    get_scraper_details: Callable[[str, str], Awaitable[ToolResult]]
    start_scraper_run: Callable[[str, list[dict[str, Any]], str, int], Awaitable[str | RetryRequest]]
    """Starts a billed run, recorded on its own so a recovered run never starts it twice."""
    check_scraper_run: Callable[[str, list[str]], Awaitable[ToolResult]]
    """Checks a run once. Polling calls it repeatedly, each check a short operation of its own."""


async def retry_as_result(result: Awaitable[T]) -> T | RetryRequest:
    """Await a result, returning a `ModelRetry` it raises as a `RetryRequest`."""
    try:
        return await result
    except ModelRetry as retry:
        return RetryRequest(retry.message)


def raise_retry(result: T | RetryRequest) -> T:
    """Return the result, or raise the `ModelRetry` a `RetryRequest` stands for."""
    if isinstance(result, RetryRequest):
        raise ModelRetry(result.message)
    return result


def defer_to_native_web_search(ctx: RunContext[Any], tool_def: ToolDefinition) -> ToolDefinition:
    """Mark `web_search` as the local fallback for the model's native web search.

    Pydantic AI then leaves it out of requests to models with native web search and sends it to the rest.
    """
    return replace(tool_def, unless_native=WebSearchTool.kind)


def validate_options(
    *,
    engine: object,
    max_results: object,
    max_page_chars: object,
    resolve_links: object,
    max_scraper_inputs: object,
    max_records_per_input: object,
    max_records_chars: object,
    scraper_wait_seconds: object,
    country: object,
    include_domains: Sequence[str],
    exclude_domains: Sequence[str],
) -> None:
    """Reject settings Bright Data or the tools can't honor, so they fail at construction instead of mid-run."""
    if engine not in ('google', 'bing'):
        raise ValueError(f"`engine` must be 'google' or 'bing', got {engine!r}")
    positive_int('max_results', max_results, limit=MAX_SEARCH_RESULTS)
    positive_int('max_page_chars', max_page_chars)
    positive_int('max_records_chars', max_records_chars)
    for name, value in (('max_page_chars', max_page_chars), ('max_records_chars', max_records_chars)):
        if isinstance(value, int) and value < _MIN_CHARS:
            raise ValueError(f'`{name}` must be at least {_MIN_CHARS}, got {value!r}')
    positive_int('resolve_links', resolve_links, limit=MAX_RESOLVED_LINKS, allow_zero=True)
    positive_int('max_scraper_inputs', max_scraper_inputs, limit=MAX_SCRAPER_INPUTS)
    positive_int('max_records_per_input', max_records_per_input, limit=1000)
    positive_int('scraper_wait_seconds', scraper_wait_seconds, limit=600, allow_zero=True)
    if country is not None and (not isinstance(country, str) or not _COUNTRY.match(country.lower())):
        raise ValueError(f'`country` must be a two-letter country code such as "us", got {country!r}')
    if include_domains and exclude_domains:
        raise ValueError('Set `include_domains` or `exclude_domains`, not both.')


def _source_list(sources: Mapping[str, str | None]) -> list[Source]:
    return [{'url': url, 'title': title} for url, title in sources.items()]


def _strip_empty(value: Any) -> Any:
    """Drop `None`, empty strings and empty collections from scraper records, which carry many unset fields."""
    if isinstance(value, Mapping):
        items = ((str(k), _strip_empty(v)) for k, v in value.items())  # pyright: ignore[reportUnknownVariableType,reportUnknownArgumentType]
        return {k: v for k, v in items if v not in (None, '', [], {})}
    if isinstance(value, list):
        return [_strip_empty(item) for item in value if item not in (None, '', [], {})]  # pyright: ignore[reportUnknownVariableType]
    return value


def _page_title(markdown: str) -> str | None:
    for line in markdown.splitlines()[:40]:
        if line.startswith('# '):
            return clip(one_line(line[2:]), _MAX_TITLE_CHARS) or None
    return None


class BrightDataToolset(FunctionToolset[AgentDepsT]):
    """Gives an agent web research and structured-data tools backed by Bright Data.

    - `web_search` searches Google or Bing through the SERP API.
    - `get_page` reads any public page as Markdown through Web Unlocker, which handles
      blocks and CAPTCHAs, in chunks the model can page through with `start`.
    - `find_scrapers`, `get_scraper_details`, `run_scraper` and `get_scraper_results` use
      Bright Data's pre-built scrapers to return structured records from sites like Amazon,
      LinkedIn, Zillow or YouTube.

    Each tool returns a `ToolReturn` whose `metadata['sources']` lists the URLs behind the
    result, so applications can render citations without parsing text. Scraper tools also put
    every record, untruncated, in `metadata['records']`.
    """

    def __init__(
        self,
        *,
        client: BrightDataClient | None = None,
        engine: SearchEngine = 'google',
        fallback_engine: bool = True,
        country: str | None = None,
        max_results: int = 10,
        max_page_chars: int = 20_000,
        resolve_links: int = 4,
        include_domains: Sequence[str] = (),
        exclude_domains: Sequence[str] = (),
        scrapers: bool = True,
        approve_scraper_runs: bool = False,
        max_scraper_inputs: int = 10,
        max_records_per_input: int = 20,
        max_records_chars: int = 30_000,
        scraper_wait_seconds: int = 60,
        defer_to_native: bool = False,
        id: str | None = None,
        operations: BrightDataOperations | None = None,
    ) -> None:
        """Configure the tools. See `BrightData` for what each option does."""
        super().__init__(id=id)
        validate_options(
            engine=engine,
            max_results=max_results,
            max_page_chars=max_page_chars,
            resolve_links=resolve_links,
            max_scraper_inputs=max_scraper_inputs,
            max_records_per_input=max_records_per_input,
            max_records_chars=max_records_chars,
            scraper_wait_seconds=scraper_wait_seconds,
            country=country,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
        )
        self._client: BrightDataClient = client if client is not None else HttpBrightDataClient()
        self._engine: SearchEngine = engine
        self._fallback_engine = fallback_engine
        self._country = country.lower() if country else None
        self._max_results = max_results
        self._max_page_chars = max_page_chars
        self._resolve_links = resolve_links
        self._include_domains = [d for d in map(normalize_domain, include_domains) if d]
        self._exclude_domains = [d for d in map(normalize_domain, exclude_domains) if d]
        self._max_scraper_inputs = max_scraper_inputs
        self._max_records_per_input = max_records_per_input
        self._max_records_chars = max_records_chars
        self._scraper_wait_seconds = scraper_wait_seconds
        self._operations = operations
        self._pages: OrderedDict[str, tuple[float, str, int | None]] = OrderedDict()
        self._details: dict[str, ScraperDetails] = {}

        read_only = ToolAnnotations(read_only=True, destructive=False, idempotent=True, open_world=True)
        self.add_function(
            self.web_search,
            name='web_search',
            prepare=defer_to_native_web_search if defer_to_native else None,
            annotations=read_only,
        )
        self.add_function(self.get_page, name='get_page', annotations=read_only)
        if scrapers:
            catalog = ToolAnnotations(read_only=True, destructive=False, idempotent=True, open_world=False)
            self.add_function(self.find_scrapers, name='find_scrapers', annotations=catalog)
            self.add_function(self.get_scraper_details, name='get_scraper_details', annotations=catalog)
            self.add_function(
                self.run_scraper,
                name='run_scraper',
                requires_approval=approve_scraper_runs,
                annotations=ToolAnnotations(
                    read_only=False, destructive=False, idempotent=False, open_world=True, long_running=True
                ),
            )
            self.add_function(self.get_scraper_results, name='get_scraper_results', annotations=read_only)

    # ---- web_search ------------------------------------------------------------------------

    async def web_search(self, query: str, country: str | None = None) -> ToolReturn[str]:
        """Search the web and return the top results, each with title, URL and description.

        Use it to find current information or the right pages, then read the most promising
        results in full with `get_page`.

        Args:
            query: The search query, written as a person would type it into a search engine.
            country: Optional two-letter country code to localize results, such as "us", "de" or "jp".

        """
        if self._operations is not None:
            return raise_retry(await self._operations.web_search(query, country))
        query = one_line(query)
        if not query:
            raise ModelRetry('The search query is empty. Pass the words to search for.')
        country = (country or self._country or '').lower() or None
        if country is not None and not _COUNTRY.match(country):
            raise ModelRetry(f'{country!r} is not a two-letter country code. Use a code such as "us" or "de".')
        hits, engine, note = await self._search(self._with_domain_operators(query), country)
        sources: dict[str, str | None] = {}
        sections: list[str] = []
        for hit in hits:
            section = self._format_hit(hit)
            if section is None or hit.url in sources:
                continue
            title = clip(one_line(hit.title), _MAX_TITLE_CHARS) or None
            sources[hit.url] = title
            sections.append(section)
            if len(sections) >= self._max_results:
                break
        engine_name = _ENGINE_NAMES[engine]
        if not sections:
            return ToolReturn(
                f'No results found on {engine_name} for {query!r}.{note}',
                metadata={'sources': [], 'engine': engine},
            )
        plural = 's' if len(sections) != 1 else ''
        joined = '\n\n---\n\n'.join(sections)
        return ToolReturn(
            f'{len(sections)} result{plural} on {engine_name} for {query!r}:{note}\n\n{joined}',
            metadata={'sources': _source_list(sources), 'engine': engine},
        )

    async def _search(self, query: str, country: str | None) -> tuple[list[SearchHit], SearchEngine, str]:
        """Search the preferred engine, then the other one once if the first gave no answer."""
        try:
            hits = await self._client.search(
                query, engine=self._engine, country=country, resolve_links=self._resolve_links
            )
            return hits, self._engine, ''
        except SearchUnavailable as first:
            if not self._fallback_engine:
                raise ModelRetry(f'{first.message} Wait a few seconds, then try again.') from first
            other: SearchEngine = 'bing' if self._engine == 'google' else 'google'
            try:
                hits = await self._client.search(
                    query, engine=other, country=country, resolve_links=self._resolve_links
                )
            except SearchUnavailable as second:
                # A failed query is locked for about 15 seconds, so an immediate retry can't succeed.
                raise ModelRetry(
                    f'{first.message} {second.message} Wait 15 seconds before trying again, or rephrase the query.'
                ) from second
            note = (
                f' ({_ENGINE_NAMES[self._engine]} was unavailable, so these results are from {_ENGINE_NAMES[other]}.)'
            )
            return hits, other, note

    def _with_domain_operators(self, query: str) -> str:
        if self._include_domains:
            return f'{query} ({" OR ".join(f"site:{d}" for d in self._include_domains)})'
        if self._exclude_domains:
            return f'{query} {" ".join(f"-site:{d}" for d in self._exclude_domains)}'
        return query

    def _format_hit(self, hit: SearchHit) -> str | None:
        """Render one result, or `None` for a result to leave out (malformed, private or outside the domain lists)."""
        hidden = is_google_redirect(hit.url)
        # Google displays a hidden address as a breadcrumb, such as 'https://www.nytimes.com › Office'.
        host = host_of((hit.display_url or '').split(' ')[0]) if hidden else host_of(hit.url)
        if not hidden and (host is None or is_private_host(host)):
            return None
        # Search operators are hints to the engine, so the domain lists are enforced on what comes back too.
        if self._include_domains and (host is None or not in_domains(host, self._include_domains)):
            return None
        # A hidden result shown by site name alone can't be checked against the exclusions, so it is left out.
        if self._exclude_domains and (host is None or in_domains(host, self._exclude_domains)):
            return None
        title = clip(one_line(hit.title), _MAX_TITLE_CHARS) or '(untitled)'
        if hidden:
            shown = clip(one_line(hit.display_url or ''), 200)
            # A `site:` search for the title usually returns the page with its real address.
            hint = f'to read it, search for its title with site:{host}' if host else '`get_page` cannot read it'
            location = f'Site: {shown} (Google hid the full address; {hint})'
        else:
            location = f'URL: {hit.url}'
        description = clip(one_line(hit.description), _MAX_DESCRIPTION_CHARS)
        return '\n'.join([f'Title: {title}', location, *([description] if description else [])])

    # ---- get_page --------------------------------------------------------------------------

    async def get_page(self, url: str, start: int = 0) -> ToolReturn[str]:
        """Read a public web page as Markdown. Pages that block bots or show CAPTCHAs still load.

        Long pages come in parts: when the result says the page continues, call again with
        the `start` it gives to read the next part.

        Args:
            url: The full URL of the page, including https://. Use a URL from the user or from
                `web_search` results; never guess one.
            start: The character offset to read from. Leave at 0 for the beginning of the page.

        """
        if self._operations is not None:
            return raise_retry(await self._operations.get_page(url, start))
        url = url.strip()
        if is_google_redirect(url):
            raise ModelRetry('This is a Google redirect link, which cannot be read. Pick a result that has a URL.')
        host = host_of(url)
        if host is None:
            raise ModelRetry(f'{url!r} is not a full http(s) URL. Pass the complete address, including https://.')
        if is_private_host(host):
            raise ModelRetry(f'{url!r} is a private or local address, which Bright Data cannot reach.')
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ModelRetry('`start` must be a character offset of 0 or more.')
        markdown, status = await self._page(url)
        total = len(markdown)
        if start >= total:
            raise ModelRetry(
                f'{url} has {total:,} characters, so there is nothing to read from {start}. Use a lower `start`.'
            )
        end = min(start + self._max_page_chars, total)
        if end < total:
            # End the part at a line break where one is near, so a part doesn't stop mid-sentence.
            cut = markdown.rfind('\n', start + self._max_page_chars * 4 // 5, end)
            end = cut + 1 if cut > start else end
        # The title comes from the page, so it goes to the metadata only: the page's own text stays inside the frame.
        title = _page_title(markdown)
        lines = [f'URL: {url}']
        if status is not None and status >= 400:
            lines.append(f'Note: the site answered HTTP {status}, so this may be an error page.')
        lines.append(
            f'Characters {start:,} to {end:,} of {total:,}' if start or end < total else f'Length: {total:,} characters'
        )
        lines.extend(['', wrap(WEB_PAGE_TAG, f'\n{markdown[start:end]}\n', url=url)])
        if end < total:
            lines.extend(['', f'The page continues. To read on, call `get_page` with start={end}.'])
        return ToolReturn('\n'.join(lines), metadata={'sources': _source_list({url: title}), 'length': total})

    async def _page(self, url: str) -> tuple[str, int | None]:
        """The page's Markdown, from a small cache when it was read in the last few minutes.

        The cache is there so paging through a long page isn't billed again. An error page is
        never cached, so the next read tries the site again.
        """
        now = time.monotonic()
        cached = self._pages.get(url)
        if cached is not None and now - cached[0] < _PAGE_CACHE_SECONDS:
            self._pages.move_to_end(url)
            return cached[1], cached[2]
        page = await self._client.fetch_page(url)
        if page.status is None or page.status < 400:
            self._pages[url] = (now, page.markdown, page.status)
            self._pages.move_to_end(url)
            while len(self._pages) > _PAGE_CACHE_SIZE:
                self._pages.popitem(last=False)
        else:
            self._pages.pop(url, None)
        return page.markdown, page.status

    # ---- scrapers --------------------------------------------------------------------------

    async def find_scrapers(self, query: str) -> ToolReturn[str]:
        """Find Bright Data pre-built scrapers that return structured data from a site.

        Use it for sites like Amazon, LinkedIn, Instagram, TikTok, YouTube, Zillow, Walmart or
        Google Maps, where a scraper gives clean JSON instead of a page of text. Then call
        `get_scraper_details` for the one that fits.

        Args:
            query: The site and the kind of data, such as "amazon products", "linkedin.com
                profiles" or a URL from the site.

        """
        if self._operations is not None:
            return raise_retry(await self._operations.find_scrapers(query))
        words: list[str] = []
        for word in one_line(query).lower().split(' '):
            host = host_of(word) if '://' in word else None
            words.append((host or word).removeprefix('www.'))
        words = [w for w in words if w]
        if not words:
            raise ModelRetry('Pass a site or data type to look for, such as "amazon products".')
        scored: list[tuple[int, ScraperInfo]] = []
        for scraper in await self._client.list_scrapers():
            haystack = f'{scraper.name} {scraper.domain}'.lower()
            score = sum(1 for w in words if w in haystack or (w.startswith('gd_') and w == scraper.scraper_id))
            if score:
                scored.append((score, scraper))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        matches = [scraper for _, scraper in scored[:10]]
        if not matches:
            return ToolReturn(
                f'No pre-built scraper matches {query!r}. Use `get_page` to read the pages instead.',
                metadata={'sources': []},
            )
        lines = [f'{len(matches)} scraper{"s" if len(matches) != 1 else ""} for {query!r}:']
        for scraper in matches:
            methods = ', '.join(scraper.methods) or 'collect_by_url'
            lines.append(f'- {scraper.name} ({scraper.domain}): scraper_id {scraper.scraper_id}; methods: {methods}')
        lines.append('Next, call `get_scraper_details` with a scraper_id and method to see the input it needs.')
        return ToolReturn('\n'.join(lines), metadata={'sources': []})

    async def get_scraper_details(self, scraper_id: str, method: str = 'collect_by_url') -> ToolReturn[str]:
        """Show what one scraper method needs as input and the main fields it returns.

        Call it before `run_scraper`, and build the input from the sample input it shows.

        Args:
            scraper_id: The scraper_id from `find_scrapers`, such as "gd_l7q7dkf244hwjntr0".
            method: One of the scraper's methods, exactly as `find_scrapers` lists it.
                "collect_by_url" reads the pages you give it; "discover_by_*" methods find
                records from a keyword, category or other starting point.

        """
        if self._operations is not None:
            return raise_retry(await self._operations.get_scraper_details(scraper_id, method))
        details = await self._scraper_details(scraper_id)
        spec = self._method(details, method)
        lines = [f'{details.name} ({scraper_id}), method {method}']
        if details.description:
            lines.append(f'About: {clip(one_line(details.description), 400)}')
        if spec.input_fields:
            lines.append('Input fields:')
            for f in spec.input_fields:
                required = 'required' if f.get('required') else 'optional'
                about = f' - {clip(one_line(str(f["description"])), 200)}' if f.get('description') else ''
                lines.append(f'- {f.get("name")} ({f.get("type", "text")}, {required}){about}')
        if spec.sample_input:
            sample = [_strip_empty(item) for item in spec.sample_input[:2]]
            lines.append(f'Sample input: {json.dumps(sample, ensure_ascii=False)}')
        if spec.output_fields:
            names = ', '.join(str(f.get('name')) for f in spec.output_fields[:40] if f.get('name'))
            lines.append(f'Main output fields: {names}')
        billing = (
            'Each record returned is billed, up to `limit_per_input` records per input.'
            if method.startswith('discover_by_')
            else 'It returns one record per input, and each record is billed.'
        )
        lines.append(f'{billing} Next, call `run_scraper` with a list of inputs shaped like the sample.')
        return ToolReturn('\n'.join(lines), metadata={'sources': []})

    async def run_scraper(
        self,
        scraper_id: str,
        inputs: list[dict[str, Any]],
        method: str = 'collect_by_url',
        limit_per_input: int = 10,
    ) -> ToolReturn[str]:
        """Run a pre-built scraper and return its structured records.

        Each record is billed, so pass only the inputs the user needs. If the run takes longer
        than the wait, the result gives a snapshot_id: collect the records later with
        `get_scraper_results`, and never start a second run for the same inputs.

        Args:
            scraper_id: The scraper_id from `find_scrapers`.
            inputs: One object per page or query, shaped like the sample input from
                `get_scraper_details`, such as [{"url": "https://www.amazon.com/dp/B0DB69CZGL"}].
            method: The method to run, exactly as `find_scrapers` lists it.
            limit_per_input: For "discover_by_*" methods, the most records to return per input.

        """
        self._check_scraper_id(scraper_id)
        self._check_method(method)
        if not isinstance(inputs, list) or not inputs or not all(isinstance(i, dict) and i for i in inputs):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ModelRetry('`inputs` must be a non-empty list of objects, such as [{"url": "https://..."}].')
        if len(inputs) > self._max_scraper_inputs:
            raise ModelRetry(f'Pass at most {self._max_scraper_inputs} inputs per run.')
        if isinstance(limit_per_input, bool) or not isinstance(limit_per_input, int) or limit_per_input < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ModelRetry('`limit_per_input` must be a positive integer.')
        limit = min(limit_per_input, self._max_records_per_input)
        for item in inputs:
            url = item.get('url')
            if isinstance(url, str) and (host_of(url) is None or is_private_host(host_of(url) or '')):
                raise ModelRetry(f'{url!r} is not a public http(s) URL. Pass full addresses, including https://.')
        if self._operations is not None:
            snapshot_id = raise_retry(await self._operations.start_scraper_run(scraper_id, inputs, method, limit))
        else:
            snapshot_id = await self.start_scraper_run(scraper_id, inputs, method, limit)
        urls = [u for i in inputs if isinstance(u := i.get('url'), str)]
        return await self._await_run(snapshot_id, urls)

    async def get_scraper_results(self, snapshot_id: str) -> ToolReturn[str]:
        """Collect the records of a scraper run that was still running, waiting a while if it still is.

        Args:
            snapshot_id: The snapshot_id `run_scraper` returned.

        """
        snapshot_id = snapshot_id.strip()
        if not _SNAPSHOT_ID.match(snapshot_id):
            raise ModelRetry(f'{snapshot_id!r} is not a snapshot ID. Use the snapshot_id `run_scraper` returned.')
        return await self._await_run(snapshot_id, [])

    async def _await_run(self, snapshot_id: str, urls: list[str]) -> ToolReturn[str]:
        """Check the run until it is done or `scraper_wait_seconds` pass, then return what it has.

        It counts checks rather than reading the clock, so a durable engine replays it the same way.
        """
        checks = 1 + int(self._scraper_wait_seconds // _POLL_SECONDS)
        result: ToolReturn[str] | None = None
        for attempt in range(checks):
            if attempt:
                await anyio.sleep(_POLL_SECONDS)
            if self._operations is not None:
                result = raise_retry(await self._operations.check_scraper_run(snapshot_id, urls))
            else:
                result = await self.check_scraper_run(snapshot_id, urls)
            metadata: Mapping[str, Any] = result.metadata or {}
            if metadata.get('status') != 'running':
                return result
        assert result is not None
        return result

    async def start_scraper_run(
        self, scraper_id: str, inputs: list[dict[str, Any]], method: str, limit_per_input: int
    ) -> str:
        """Start a billed scraper run and return its snapshot ID. Inputs must already be checked."""
        return await self._client.trigger_scraper(scraper_id, method, inputs, limit_per_input)

    async def check_scraper_run(self, snapshot_id: str, urls: list[str]) -> ToolReturn[str]:
        """Check a scraper run once and render its state or records."""
        try:
            snapshot = await self._client.get_snapshot(snapshot_id)
        except ModelRetry as retry:
            # The run goes on regardless, so the model must collect it, not start another billed run.
            raise ModelRetry(
                f'{retry.message} The scraper run is not lost: call `get_scraper_results` with snapshot_id '
                f'{snapshot_id} to collect it. Do not run the scraper again.'
            ) from retry
        return self._snapshot_result(snapshot, urls)

    async def _scraper_details(self, scraper_id: str) -> ScraperDetails:
        self._check_scraper_id(scraper_id)
        details = self._details.get(scraper_id)
        if details is None:
            details = self._details[scraper_id] = await self._client.scraper_details(scraper_id)
        return details

    @staticmethod
    def _method(details: ScraperDetails, method: str) -> ScraperMethod:
        spec = details.methods.get(method)
        if spec is None:
            available = ', '.join(details.methods) or 'none listed'
            raise ModelRetry(f'{details.name or details.scraper_id} has no method {method!r}. Available: {available}.')
        return spec

    @staticmethod
    def _check_scraper_id(scraper_id: str) -> None:
        if not _SCRAPER_ID.match(scraper_id):
            raise ModelRetry(
                f'{scraper_id!r} is not a scraper_id. Use one from `find_scrapers`, such as "gd_l7q7dkf244hwjntr0".'
            )

    @staticmethod
    def _check_method(method: str) -> None:
        if not _METHOD.match(method):
            raise ModelRetry(f'{method!r} is not a scraper method. Use one exactly as `find_scrapers` lists it.')

    def _snapshot_result(self, snapshot: Snapshot, urls: Sequence[str]) -> ToolReturn[str]:
        sources = _source_list(dict.fromkeys(urls))
        meta: dict[str, Any] = {'sources': sources, 'snapshot_id': snapshot.snapshot_id, 'status': snapshot.status}
        if snapshot.status == 'running':
            return ToolReturn(
                f'The scraper run is still collecting data (snapshot_id {snapshot.snapshot_id}). Call '
                '`get_scraper_results` with this snapshot_id later to collect the records. Do not run the scraper '
                'again: each run is billed.',
                metadata=meta,
            )
        if snapshot.status == 'canceled':
            return ToolReturn(
                f'The scraper run {snapshot.snapshot_id} was canceled, so it has no records.', metadata=meta
            )
        if snapshot.status == 'failed':
            raise ModelRetry('Bright Data could not collect the data. Retry once; if it fails again, tell the user.')
        records = [_strip_empty(record) for record in snapshot.records]
        meta['records'] = records
        if not records:
            return ToolReturn(f'The scraper run {snapshot.snapshot_id} finished with no records.', metadata=meta)
        rendered: list[str] = []
        used = 0
        for record in records:
            text = json.dumps(record, ensure_ascii=False, separators=(',', ':'))
            if rendered and used + len(text) > self._max_records_chars:
                break
            if len(text) > self._max_records_chars:
                text = f'{text[: max(self._max_records_chars - 40, 0)]}… [record truncated]'
            rendered.append(text)
            used += len(text)
        failed = sum(1 for r in records if isinstance(r, dict) and ('error' in r or 'error_code' in r))
        lines = [
            f'{len(records)} record{"s" if len(records) != 1 else ""} from snapshot {snapshot.snapshot_id}, one JSON object per line:'
        ]
        if failed:
            lines.append(
                f'{failed} record{"s have" if failed != 1 else " has"} an "error" field explaining an input that failed.'
            )
        lines.append(wrap(SCRAPER_RECORDS_TAG, '\n' + '\n'.join(rendered) + '\n', snapshot_id=snapshot.snapshot_id))
        if len(rendered) < len(records):
            lines.append(
                f'Showing {len(rendered)} of {len(records)} records to fit the output limit. Tell the user the rest '
                'were collected but not shown.'
            )
        return ToolReturn('\n'.join(lines), metadata=meta)
