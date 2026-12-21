"""Collect structured product data with a pre-built scraper, approving the billed run first.

BRIGHTDATA_API_KEY=... ANTHROPIC_API_KEY=... python examples/structured_data.py
"""

from __future__ import annotations

from pydantic import BaseModel
from pydantic_ai import Agent, DeferredToolRequests, DeferredToolResults

from pydantic_ai_brightdata import BrightData


class Product(BaseModel):
    title: str
    price: float | None
    currency: str | None
    rating: float | None
    reviews_count: int | None


agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[BrightData(approve_scraper_runs=True, max_scraper_inputs=5)],
    output_type=[list[Product], DeferredToolRequests],
)


def main() -> None:
    result = agent.run_sync(
        'Get the title, price, rating and review count of https://www.amazon.com/dp/B0DB69CZGL '
        'and https://www.amazon.com/dp/B0CX23V2ZK.'
    )
    while isinstance(result.output, DeferredToolRequests):
        decisions = DeferredToolResults()
        for call in result.output.approvals:
            answer = input(f'Run {call.tool_name} with {call.args}? Each record is billed. [y/N] ')
            decisions.approvals[call.tool_call_id] = answer.strip().lower() == 'y'
        result = agent.run_sync(message_history=result.all_messages(), deferred_tool_results=decisions)
    for product in result.output:
        print(product)


if __name__ == '__main__':
    main()
