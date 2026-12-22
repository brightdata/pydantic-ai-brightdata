# pydantic-ai-brightdata

[![PyPI](https://img.shields.io/pypi/v/pydantic-ai-brightdata)](https://pypi.org/project/pydantic-ai-brightdata/)
[![Python](https://img.shields.io/pypi/pyversions/pydantic-ai-brightdata)](https://pypi.org/project/pydantic-ai-brightdata/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Live web data for [Pydantic AI](https://pydantic.dev/docs/ai/overview/) agents, backed by [Bright Data](https://brightdata.com/?utm_source=alg&utm_medium=referral&utm_campaign=oss-repos&utm_content=pydantic-ai-brightdata).

One capability gives your agent Google and Bing search, any public page as Markdown (including pages that block bots or show CAPTCHAs), and structured JSON records from 1,200+ sites such as Amazon, LinkedIn, Zillow and YouTube.

```python
from pydantic_ai import Agent
from pydantic_ai_brightdata import BrightData

agent = Agent('anthropic:claude-sonnet-5-5', capabilities=[BrightData()])
result = agent.run_sync('What changed in the latest Python release? Cite your sources.')
print(result.output)
```

## Install

```bash
pip install pydantic-ai-brightdata
```

It needs Python 3.11+ and `pydantic-ai-slim` 2.83 or later, and adds no other dependencies. Install your model provider's extra too, such as `pip install "pydantic-ai-slim[anthropic]"` for the examples below.

Create an API key in the [Bright Data control panel](https://brightdata.com/cp/setting/users?utm_source=alg&utm_medium=referral&utm_campaign=oss-repos&utm_content=pydantic-ai-brightdata) and set it:

```bash
export BRIGHTDATA_API_KEY=...
```

On first use the capability creates the two zones it needs, `pydantic_ai_serp` and `pydantic_ai_unlocker`. Creating zones needs a key with admin rights. To use zones you already have, set `BRIGHTDATA_SERP_ZONE` and `BRIGHTDATA_UNLOCKER_ZONE`.

## Tools

| Tool | What it does | Bright Data product |
| --- | --- | --- |
| `web_search(query, country=None)` | Google or Bing results with title, URL and description, localized by country on request | SERP API |
| `get_page(url, start=0)` | Any public page as Markdown. Long pages come in parts the model reads on with `start`, without paying for the page again | Web Unlocker |
| `find_scrapers(query)` | Finds a pre-built scraper for a site, such as "amazon products" or a LinkedIn URL | Scraper catalog |
| `get_scraper_details(scraper_id, method)` | Shows the input a scraper needs, a sample input and the fields it returns | Web Scraper API |
| `run_scraper(scraper_id, inputs, method, limit_per_input)` | Runs the scraper and returns its records as JSON | Web Scraper API |
| `get_scraper_results(snapshot_id)` | Collects the records of a run that took longer than the wait | Web Scraper API |

Leave the four scraper tools out with `BrightData(scrapers=False)`.

## What makes it agent-ready

- **Untrusted content is framed.** Page text and scraper records arrive inside `<web_page>` and `<scraper_records>` tags. Any closing tag inside the content is escaped, so a page can't break out of its frame and pose as the tool's own output. The default instructions tell the model to treat web content as data.
- **Errors the model can act on.** A bad URL, a missing page or a busy engine raises `ModelRetry` with the next step to take. A rejected key, an empty balance or a missing zone raises `UserError` for you, instead of burning retries.
- **Search that keeps working.** When Google shows a CAPTCHA or fails, `web_search` asks Bing once, and says so in the result. Domain filters are sent to the engine as `site:` operators and enforced again on what comes back.
- **Billed actions stay in your control.** `run_scraper` caps inputs and records per call. When a run is still collecting, it returns a snapshot ID and tells the model to collect the records later instead of starting the run again. It can also require your approval before each run (`approve_scraper_runs=True`).
- **Citations without parsing.** Every tool returns a `ToolReturn` whose `metadata['sources']` lists the URLs and titles behind the result. Scraper tools also put every record, untruncated, in `metadata['records']`.
- **Durable execution.** Each Bright Data request runs as a [durable operation](https://pydantic.dev/docs/ai/capabilities/durable_execution/overview/) under a stable `id`, so a recovered run reuses the recorded result instead of paying for the request again. Starting a scraper run is an operation of its own, recorded before any polling. See [Durable execution](#durable-execution).
- **Works with the model's own tools.** `native=True` uses the model's built-in web search where it has one and Bright Data's elsewhere. `web_search_tool()` and `web_fetch_tool()` plug into the core `WebSearch` and `WebFetch` capabilities.
- **Declarative agents.** The capability loads from an agent spec through the `pydantic_ai.capabilities` entry point.

## Examples

### Research with citations

```python
from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai_brightdata import BrightData

agent = Agent('anthropic:claude-sonnet-5-5', capabilities=[BrightData(scrapers=False, country='us')])
result = agent.run_sync('Compare the three most popular Python web frameworks in 2026.')

for message in result.all_messages():
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.metadata:
            for source in part.metadata.get('sources', []):
                print(source['url'])
```

### Structured data from a site

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai_brightdata import BrightData


class Product(BaseModel):
    title: str
    price: float | None
    rating: float | None


agent = Agent('anthropic:claude-sonnet-5-5', capabilities=[BrightData()], output_type=list[Product])
result = agent.run_sync('Get title, price and rating for https://www.amazon.com/dp/B0DB69CZGL')
print(result.output)
```

### Approve each billed scraper run

```python
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai_brightdata import BrightData

agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[BrightData(approve_scraper_runs=True)],
    output_type=[str, DeferredToolRequests],
)
result = agent.run_sync('Collect the 10 newest Zillow listings in Austin, TX.')
if isinstance(result.output, DeferredToolRequests):
    for call in result.output.approvals:
        print(call.tool_name, call.args)  # show the user what will be billed
    approved = DeferredToolResults(approvals={call.tool_call_id: True for call in result.output.approvals})
    result = agent.run_sync(message_history=result.all_messages(), deferred_tool_results=approved)
print(result.output)
```

### Agent spec

```yaml
# agent.yaml
model: anthropic:claude-sonnet-5-5
instructions: You are a market researcher.
capabilities:
  - BrightData:
      engine: google
      country: de
      max_results: 8
      exclude_domains: [pinterest.com]
```

YAML specs need PyYAML (`pip install "pydantic-ai-slim[spec]"`).

```python
from pydantic_ai import Agent
from pydantic_ai.agent.spec import CapabilityNamespace

agent = Agent.from_file('agent.yaml', capability_namespace=CapabilityNamespace(entry_points='pydantic_ai.capabilities'))
```

More in [examples/](examples).

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `engine` | `'google'` | Search engine for `web_search`: `'google'` or `'bing'` |
| `fallback_engine` | `True` | Search the other engine once when the first gives no answer |
| `country` | `None` | Default two-letter country code for searches; the model can pass one per search |
| `max_results` | `10` | Results per search, 1 to 20 |
| `resolve_links` | `4` | Top Google results to return with their real address, 0 to 30. Each extra position adds time: a search takes about 6 seconds with 4, and often 20 seconds or more with 8 |
| `include_domains` / `exclude_domains` | `[]` | Only return, or never return, results from these domains and their subdomains |
| `max_page_chars` | `20000` | Characters per `get_page` call; longer pages come in parts |
| `scrapers` | `True` | Add the four scraper tools |
| `approve_scraper_runs` | `False` | Require approval before each `run_scraper` call |
| `max_scraper_inputs` | `10` | Most inputs per `run_scraper` call, 1 to 100 |
| `max_records_per_input` | `20` | Most records a `discover_by_*` method may return per input |
| `max_records_chars` | `30000` | Characters of records the model sees; all records still go to `metadata['records']` |
| `scraper_wait_seconds` | `60` | How long `run_scraper` waits before returning a snapshot ID to collect later |
| `guidance` | `None` | Replace the default instructions; `''` adds none |
| `native` | `False` | Prefer the model's native web search, with Bright Data's as the fallback |
| `client` | `None` | A `BrightDataClient`; `None` builds `HttpBrightDataClient` from the environment |
| `id` | `'brightdata'` | Stable identity for durable execution |

To configure the client in code:

```python
from pydantic_ai_brightdata import BrightData, HttpBrightDataClient

client = HttpBrightDataClient(api_key='...', serp_zone='my_serp', unlocker_zone='my_unlocker', create_zones=False)
capability = BrightData(client=client)
```

`BrightDataToolset` holds the same tools without the instructions, for code that composes toolsets directly.

## Durable execution

Under durable execution each Bright Data request is recorded under the capability's `id` (`'brightdata'` by default), so a recovered run reuses the result instead of paying again. DBOS runs function tools in workflow code, so there each request, and each check of a scraper run, is its own step. Temporal and Prefect record each tool call in its own activity or task.

On Temporal an activity has 60 seconds by default. A page read can take up to two minutes, and `run_scraper` waits up to `scraper_wait_seconds` for records, so a timed-out activity would be retried and could start the scraper run again. Give the tool calls more time than that, keyed by the capability's `id`:

```python
from datetime import timedelta

from temporalio.workflow import ActivityConfig

from pydantic_ai.durable_exec.temporal import TemporalDurability

durability = TemporalDurability(
    toolset_activity_config={'brightdata': ActivityConfig(start_to_close_timeout=timedelta(minutes=4))}
)
```

## Google's hidden addresses

Google hides many result addresses behind redirect links that can't be read as pages. Bright Data resolves the top `resolve_links` positions. The tool still lists the other results with the site they belong to, and tells the model to search for the page's title with a `site:` filter, which returns its real address.

## Testing your agent

Pass any object with the `BrightDataClient` methods as `client` to run your agent without network access:

```python
from pydantic_ai_brightdata import BrightData, Page, SearchHit


class FakeClient:
    async def search(self, query, *, engine, country, resolve_links):
        return [SearchHit('Example', 'https://example.com/', 'An example page.')]

    async def fetch_page(self, url):
        return Page(url, '# Example\n\nHello.', 200)

    # Add list_scrapers, scraper_details, trigger_scraper and get_snapshot if your agent uses scrapers.


capability = BrightData(client=FakeClient(), scrapers=False)
```

## Pricing

Bright Data's free tier includes 5,000 credits a month, shared across products. Reading pages uses the Web Unlocker API, which also needs a verified business email and a payment method on the account. A search, a page read or a scraper record uses one credit. See [pricing](https://brightdata.com/pricing?utm_source=alg&utm_medium=referral&utm_campaign=oss-repos&utm_content=pydantic-ai-brightdata) for paid plans.

## Development

```bash
pip install -e . pytest pytest-asyncio ruff pyright
pytest                                   # offline tests
BRIGHTDATA_API_KEY=... pytest -m live    # against the real API; one scraper record is billed
ruff check . && ruff format --check . && pyright
```

## License

MIT
