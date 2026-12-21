"""The flows the README and examples show, run against a scripted model and a fake client."""

from __future__ import annotations

from pathlib import Path

from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults
from pydantic_ai.agent.spec import CapabilityNamespace
from pydantic_ai.models.test import TestModel

from pydantic_ai_brightdata import BrightData, Page, SearchHit, Snapshot

from .conftest import AMAZON_ID, FakeClient
from .test_capability import scripted

EXAMPLES = Path(__file__).parent.parent / 'examples'


async def test_approval_then_resume(fake: FakeClient) -> None:
    fake.snapshots = [Snapshot('s_m1a2b3c4d5', 'ready', ({'title': 'Listing'},))]
    model = scripted(('run_scraper', {'scraper_id': AMAZON_ID, 'inputs': [{'url': 'https://www.zillow.com/x'}]}))
    agent = Agent(
        model,
        capabilities=[BrightData(client=fake, approve_scraper_runs=True)],
        output_type=[str, DeferredToolRequests],
    )
    result = await agent.run('Collect listings.')
    assert isinstance(result.output, DeferredToolRequests)
    assert fake.count('trigger_scraper') == 0
    approved = DeferredToolResults(approvals={call.tool_call_id: True for call in result.output.approvals})
    result = await agent.run(message_history=result.all_messages(), deferred_tool_results=approved)
    assert result.output == 'Done.'
    assert fake.count('trigger_scraper') == 1


async def test_denied_run_is_not_billed(fake: FakeClient) -> None:
    model = scripted(('run_scraper', {'scraper_id': AMAZON_ID, 'inputs': [{'url': 'https://www.zillow.com/x'}]}))
    agent = Agent(
        model,
        capabilities=[BrightData(client=fake, approve_scraper_runs=True)],
        output_type=[str, DeferredToolRequests],
    )
    result = await agent.run('Collect listings.')
    assert isinstance(result.output, DeferredToolRequests)
    denied = DeferredToolResults(approvals={call.tool_call_id: False for call in result.output.approvals})
    await agent.run(message_history=result.all_messages(), deferred_tool_results=denied)
    assert fake.count('trigger_scraper') == 0


def test_example_agent_spec_loads() -> None:
    agent = Agent.from_file(
        EXAMPLES / 'agent.yaml',
        capability_namespace=CapabilityNamespace(entry_points='pydantic_ai.capabilities'),
        model=TestModel(call_tools=[]),
    )
    result = agent.run_sync('hi')
    assert isinstance(result.output, str)


def test_example_scripts_import() -> None:
    for script in ('research.py', 'structured_data.py'):
        source = (EXAMPLES / script).read_text()
        compile(source, script, 'exec')
        assert 'BrightData(' in source


async def test_readme_fake_client() -> None:
    class ReadmeFakeClient:
        async def search(self, query: str, *, engine: str, country: str | None, resolve_links: int) -> list[SearchHit]:
            return [SearchHit('Example', 'https://example.com/', 'An example page.')]

        async def fetch_page(self, url: str) -> Page:
            return Page(url, '# Example\n\nHello.', 200)

    capability = BrightData[object](client=ReadmeFakeClient(), scrapers=False)  # pyright: ignore[reportArgumentType]
    model = scripted(('web_search', {'query': 'x'}), ('get_page', {'url': 'https://example.com/'}))
    result = await Agent(model, capabilities=[capability]).run('Go.')
    assert result.output == 'Done.'
