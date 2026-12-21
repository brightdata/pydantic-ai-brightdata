"""Research a question on the live web and print the answer with its sources.

BRIGHTDATA_API_KEY=... ANTHROPIC_API_KEY=... python examples/research.py "your question"
"""

from __future__ import annotations

import sys

from pydantic_ai import Agent
from pydantic_ai.messages import ToolReturnPart

from pydantic_ai_brightdata import BrightData

agent = Agent(
    'anthropic:claude-sonnet-5-5',
    capabilities=[BrightData(scrapers=False)],
    instructions='Answer in a few short paragraphs, then list the URLs you relied on.',
)


def main() -> None:
    question = ' '.join(sys.argv[1:]) or 'What are the main changes in the latest stable Python release?'
    result = agent.run_sync(question)
    print(result.output)
    print('\nSources the tools returned:')
    seen: set[str] = set()
    for message in result.all_messages():
        for part in message.parts:
            if isinstance(part, ToolReturnPart) and part.metadata:
                for source in part.metadata.get('sources', []):
                    if source['url'] not in seen:
                        seen.add(source['url'])
                        print(f'- {source["url"]}')


if __name__ == '__main__':
    main()
