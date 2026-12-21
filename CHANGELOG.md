# Changelog

## 0.1.0 (unreleased)

First release.

- `BrightData` capability and `BrightDataToolset` with six tools: `web_search`, `get_page`, `find_scrapers`,
  `get_scraper_details`, `run_scraper` and `get_scraper_results`.
- Google and Bing search through the SERP API, with country targeting, domain filters and a fallback to the
  other engine.
- Page reads as Markdown through Web Unlocker, read in parts with `start` and cached so paging isn't billed again.
- Structured records from Bright Data's pre-built scrapers, with input limits, optional approval before each
  run, and snapshot IDs for runs that take longer than the wait.
- Durable operations, native web search deferral, `web_search_tool()` / `web_fetch_tool()` for the core
  `WebSearch` and `WebFetch` capabilities, and agent spec support through the `pydantic_ai.capabilities`
  entry point.
