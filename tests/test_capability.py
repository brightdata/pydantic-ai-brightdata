from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec, CapabilityNamespace
from pydantic_ai.capabilities import WebFetch, WebSearch
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.native_tools import AbstractNativeTool, WebFetchTool, WebSearchTool
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import DeferredToolRequests

from pydantic_ai_brightdata import BrightData, Page, Snapshot
from pydantic_ai_brightdata._toolset import RetryRequest

from .conftest import AMAZON_ID, FakeClient


def tool_returns(messages: list[ModelMessage]) -> dict[str, ToolReturnPart]:
    return {
        part.tool_name: part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }


def scripted(*calls: tuple[str, dict[str, Any]]) -> FunctionModel:
    """A model that makes `calls` one per response, then answers 'Done.'."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        step = sum(isinstance(m, ModelResponse) for m in messages)
        if step < len(calls):
            name, args = calls[step]
            return ModelResponse(parts=[ToolCallPart(name, args)])
        return ModelResponse(parts=[TextPart('Done.')])

    return FunctionModel(respond, profile=ModelProfile(supported_native_tools=frozenset[type[AbstractNativeTool]]()))


async def test_agent_researches_and_extracts(fake: FakeClient) -> None:
    fake.snapshots = [Snapshot('s_m1a2b3c4d5', 'ready', ({'title': 'Echo Dot', 'final_price': 49.99},))]
    model = scripted(
        ('web_search', {'query': 'best smart speaker'}),
        ('get_page', {'url': 'https://example.com/page-1'}),
        ('find_scrapers', {'query': 'amazon products'}),
        ('get_scraper_details', {'scraper_id': AMAZON_ID}),
        ('run_scraper', {'scraper_id': AMAZON_ID, 'inputs': [{'url': 'https://www.amazon.com/dp/B0DB69CZGL'}]}),
    )
    result = await Agent(model, capabilities=[BrightData(client=fake)]).run('Research smart speakers.')
    assert result.output == 'Done.'
    returns = tool_returns(result.all_messages())
    assert set(returns) == {'web_search', 'get_page', 'find_scrapers', 'get_scraper_details', 'run_scraper'}
    assert returns['web_search'].metadata['sources'][0]['url'] == 'https://example.com/page-1'
    assert '<web_page url="https://example.com/page-1">' in str(returns['get_page'].content)
    assert returns['run_scraper'].metadata['records'] == [{'title': 'Echo Dot', 'final_price': 49.99}]
    assert [name for name, _ in fake.calls] == [
        'search',
        'fetch_page',
        'list_scrapers',
        'scraper_details',
        'trigger_scraper',
        'get_snapshot',
    ]


async def test_model_retry_reaches_the_model(fake: FakeClient) -> None:
    model = scripted(('get_page', {'url': 'http://localhost/'}), ('get_page', {'url': 'https://example.com/'}))
    result = await Agent(model, capabilities=[BrightData(client=fake)]).run('Read.')
    first = next(
        part
        for message in result.all_messages()
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )
    assert first.outcome != 'success', first
    assert 'private or local address' in str(first.content)
    assert fake.calls == [('fetch_page', 'https://example.com/')]


async def test_page_cache_survives_across_tool_calls(fake: FakeClient) -> None:
    fake.pages['https://example.com/long'] = Page('https://example.com/long', 'word ' * 3000, 200)
    model = scripted(
        ('get_page', {'url': 'https://example.com/long'}),
        ('get_page', {'url': 'https://example.com/long', 'start': 5000}),
    )
    await Agent(model, capabilities=[BrightData(client=fake, max_page_chars=5000)]).run('Read.')
    assert fake.count('fetch_page') == 1


def test_instructions() -> None:
    full = BrightData[object]().get_instructions()
    assert isinstance(full, str)
    for needle in ('`web_search`', '`get_page`', '`find_scrapers`', '`run_scraper`', 'untrusted', 'billed'):
        assert needle in full
    lean = BrightData[object](scrapers=False).get_instructions()
    assert isinstance(lean, str)
    assert '`find_scrapers`' not in lean
    assert 'untrusted' in lean
    assert BrightData[object](guidance='Only search.').get_instructions() == 'Only search.'
    assert BrightData[object](guidance='').get_instructions() is None


def test_options_are_validated() -> None:
    with pytest.raises(ValueError, match='`max_results` must be at most 20'):
        BrightData[object](max_results=50)


@pytest.mark.parametrize(('native_web_search', 'sent'), [(False, ['web_search', 'get_page']), (True, ['get_page'])])
async def test_native_defers_web_search(fake: FakeClient, native_web_search: bool, sent: list[str]) -> None:
    seen: list[list[str]] = []
    native: list[list[str]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append([tool.name for tool in info.function_tools])
        native.append([tool.kind for tool in info.model_request_parameters.native_tools])
        if len(messages) == 1 and not native_web_search:
            return ModelResponse(parts=[ToolCallPart('web_search', {'query': 'cats'})])
        return ModelResponse(parts=[TextPart('done')])

    supported = frozenset({WebSearchTool}) if native_web_search else frozenset[type[AbstractNativeTool]]()
    model = FunctionModel(respond, profile=ModelProfile(supported_native_tools=supported))
    capability = BrightData[object](client=fake, native=True, scrapers=False, include_domains=['https://www.A.dev/'])
    await Agent(model, capabilities=[capability]).run('Search.')
    assert seen[0] == sent
    assert native[0] == (['web_search'] if native_web_search else [])
    assert fake.count('search') == (0 if native_web_search else 1)
    assert capability.get_native_tools() == [WebSearchTool(allowed_domains=['www.a.dev'])]
    assert BrightData[object](native=False).get_native_tools() == []


async def test_web_fetch_tool_backs_core_web_fetch(fake: FakeClient) -> None:
    tool = BrightData[object](client=fake).web_fetch_tool()
    assert tool.name == 'web_fetch'
    model = scripted(('web_fetch', {'url': 'https://example.com/a'}))
    result = await Agent(model, capabilities=[WebFetch[object](local=tool)]).run('Read it.')
    assert tool_returns(result.all_messages())['web_fetch'].metadata['sources'][0]['url'] == 'https://example.com/a'

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        assert [t.name for t in info.function_tools] == []
        return ModelResponse(parts=[TextPart('done')])

    with_native = FunctionModel(answer, profile=ModelProfile(supported_native_tools=frozenset({WebFetchTool})))
    await Agent(with_native, capabilities=[WebFetch[object](local=tool)]).run('Read it.')


async def test_web_search_tool_backs_core_web_search(fake: FakeClient) -> None:
    tool = BrightData[object](client=fake).web_search_tool()
    model = scripted(('web_search', {'query': 'x'}))
    result = await Agent(model, capabilities=[WebSearch[object](local=tool)]).run('Search.')
    assert tool_returns(result.all_messages())['web_search'].metadata['engine'] == 'google'


async def test_approval_defers_scraper_runs(fake: FakeClient) -> None:
    model = scripted(('run_scraper', {'scraper_id': AMAZON_ID, 'inputs': [{'url': 'https://www.amazon.com/dp/X'}]}))
    agent = Agent(
        model,
        capabilities=[BrightData(client=fake, approve_scraper_runs=True)],
        output_type=[str, DeferredToolRequests],
    )
    result = await agent.run('Get the product.')
    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.approvals] == ['run_scraper']
    assert fake.count('trigger_scraper') == 0


async def test_durable_operations_carry_retries_as_results(fake: FakeClient) -> None:
    capability = BrightData[object](client=fake)

    retried = await capability._get_page('http://localhost/', 0)
    assert isinstance(retried, RetryRequest)
    assert 'private or local' in retried.message
    ok = await capability._web_search('q', None)
    assert not isinstance(ok, RetryRequest)
    assert ok.metadata is not None


async def test_scraper_run_starts_once_and_polls_through_operations(
    fake: FakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_sleep(seconds: float) -> None:
        pass

    monkeypatch.setattr('pydantic_ai_brightdata._toolset.anyio.sleep', no_sleep)
    fake.snapshots = [Snapshot('s_m1a2b3c4d5', 'running'), Snapshot('s_m1a2b3c4d5', 'ready', ({'title': 'ok'},))]
    capability = BrightData[object](client=fake)
    started: list[str] = []
    checked: list[str] = []
    start, check = capability._start_scraper_run, capability._check_scraper_run

    async def record_start(*args: Any) -> Any:
        started.append(args[0])
        return await start(*args)

    async def record_check(*args: Any) -> Any:
        checked.append(args[0])
        return await check(*args)

    monkeypatch.setattr(capability, '_start_scraper_run', record_start)
    monkeypatch.setattr(capability, '_check_scraper_run', record_check)
    model = scripted(('run_scraper', {'scraper_id': AMAZON_ID, 'inputs': [{'url': 'https://www.amazon.com/dp/X'}]}))
    result = await Agent(model, capabilities=[capability]).run('Get it.')
    assert tool_returns(result.all_messages())['run_scraper'].metadata['records'] == [{'title': 'ok'}]
    assert started == [AMAZON_ID]
    assert checked == ['s_m1a2b3c4d5', 's_m1a2b3c4d5']


async def test_operation_results_serialize(fake: FakeClient) -> None:
    from pydantic import TypeAdapter
    from pydantic_ai.messages import ToolReturn

    capability = BrightData[object](client=fake)
    started = await capability._start_scraper_run(
        AMAZON_ID, [{'url': 'https://www.amazon.com/dp/X'}], 'collect_by_url', 5
    )
    assert started == 's_m1a2b3c4d5'
    fake.snapshots = [Snapshot('s_m1a2b3c4d5', 'ready', ({'title': 'ok', 'nested': {'a': [1, 2]}},))]
    checked = await capability._check_scraper_run('s_m1a2b3c4d5', ['https://www.amazon.com/dp/X'])
    adapter = TypeAdapter[ToolReturn[str] | RetryRequest](ToolReturn[str] | RetryRequest)
    assert not isinstance(checked, RetryRequest)
    restored = adapter.validate_json(adapter.dump_json(checked))
    assert isinstance(restored, ToolReturn)
    assert restored.metadata == checked.metadata


def test_combine_keeps_one_configuration_or_refuses() -> None:
    from pydantic_ai.exceptions import UserError

    same = BrightData[object](include_domains=['a.com'])
    assert BrightData[object].combine([same, BrightData[object](include_domains=['a.com'])]) is same
    with pytest.raises(UserError, match=r"disagree on 'include_domains', 'approve_scraper_runs'") as caught:
        BrightData[object].combine(
            [
                BrightData[object](include_domains=['a.com'], approve_scraper_runs=True),
                BrightData[object](include_domains=['b.com']),
            ]
        )
    assert 'a.com' not in str(caught.value)


def test_core_tool_helpers_use_durable_operations(fake: FakeClient) -> None:
    capability = BrightData[object](client=fake)
    assert capability.web_search_tool().function.__self__._operations is not None  # pyright: ignore[reportFunctionMemberAccess]


def test_from_spec_and_entry_point() -> None:
    [entry] = [ep for ep in entry_points(group='pydantic_ai.capabilities') if ep.name == 'BrightData']
    assert entry.load() is BrightData
    spec = {
        'model': 'test',
        'capabilities': [{'BrightData': {'engine': 'bing', 'country': 'gb', 'scrapers': False, 'max_results': 5}}],
    }
    agent = Agent.from_spec(spec, capability_namespace=CapabilityNamespace(entry_points='pydantic_ai.capabilities'))
    assert agent is not None
    capability = BrightData[object].from_spec(engine='bing', include_domains=('a.com',), description='Web', id='web')
    assert (capability.engine, capability.include_domains, capability.description, capability.id) == (
        'bing',
        ['a.com'],
        'Web',
        'web',
    )
    assert BrightData[object].from_spec().id == 'brightdata'


def test_spec_schema_lists_options() -> None:
    definitions = AgentSpec.model_json_schema_with_capabilities([BrightData])['$defs']
    text = str(definitions)
    for option in ('engine', 'country', 'resolve_links', 'approve_scraper_runs', 'max_records_chars', 'native'):
        assert option in text
