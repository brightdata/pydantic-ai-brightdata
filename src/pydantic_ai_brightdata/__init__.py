"""Bright Data for Pydantic AI: web search, unblocked page reads and structured data from 1,200+ sites."""

from pydantic_ai_brightdata._capability import BrightData
from pydantic_ai_brightdata._client import (
    BrightDataClient,
    HttpBrightDataClient,
    Page,
    ScraperDetails,
    ScraperInfo,
    ScraperMethod,
    SearchEngine,
    SearchHit,
    SearchUnavailable,
    Snapshot,
    SnapshotStatus,
)
from pydantic_ai_brightdata._toolset import BrightDataToolset, Source
from pydantic_ai_brightdata._version import __version__

__all__ = (
    'BrightData',
    'BrightDataClient',
    'BrightDataToolset',
    'HttpBrightDataClient',
    'Page',
    'ScraperDetails',
    'ScraperInfo',
    'ScraperMethod',
    'SearchEngine',
    'SearchHit',
    'SearchUnavailable',
    'Snapshot',
    'SnapshotStatus',
    'Source',
    '__version__',
)
