"""Helpers for text the model sees."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlsplit

_IPV4_SHORTHAND = re.compile(r'^(0x[0-9a-f]+|[0-9]+)(\.(0x[0-9a-f]+|[0-9]+)){0,3}$')


def one_line(text: str) -> str:
    """Collapse whitespace, so third-party text can't start a line that reads as the tool's own labels."""
    return ' '.join(text.split())


def clip(text: str, max_chars: int) -> str:
    """Limit a short piece of third-party text, such as a title, to `max_chars`, ending it with `…` when cut."""
    return text if len(text) <= max_chars else f'{text[: max_chars - 1].rstrip()}…'


def positive_int(name: str, value: object, *, limit: int | None = None, allow_zero: bool = False) -> int:
    """Reject a setting that is not a positive integer, or is above `limit`.

    A config-driven caller can pass a float, a string or a `bool`, which would only fail later
    and less clearly, so they fail here.
    """
    lowest = 0 if allow_zero else 1
    if isinstance(value, bool) or not isinstance(value, int) or value < lowest:
        kind = 'a non-negative integer' if allow_zero else 'a positive integer'
        raise ValueError(f'`{name}` must be {kind}, got {value!r}')
    if limit is not None and value > limit:
        raise ValueError(f'`{name}` must be at most {limit}, got {value!r}')
    return value


def host_of(url: str) -> str | None:
    """The lowercase host of an absolute `http(s)` URL without credentials, or `None`."""
    if not url or len(url) > 2048 or any(char.isspace() or not char.isprintable() for char in url):
        return None
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # raises `ValueError` on a malformed or out-of-range port
    except ValueError:
        return None
    if (
        parts.scheme not in ('http', 'https')
        or not host
        or parts.username
        or parts.password
        or '\\' in parts.netloc
        or '%' in host
    ):
        return None
    return host.rstrip('.').lower()


def normalize_domain(domain: str) -> str:
    """A domain as the user wrote it, reduced to its lowercase host: `https://www.Example.com/x` becomes `www.example.com`."""
    cleaned = domain.strip().lower()
    if '://' in cleaned:
        cleaned = host_of(cleaned) or ''
    return cleaned.split('/')[0].strip('.')


def in_domains(host: str, domains: list[str]) -> bool:
    """Whether `host` is one of `domains` or a subdomain of one, the way a `site:` operator matches."""
    bare = host.removeprefix('www.')
    return any(
        candidate == domain or candidate.endswith(f'.{domain}')
        for domain in (d.removeprefix('www.') for d in domains)
        for candidate in (host, bare)
    )


def is_private_host(host: str) -> bool:
    """Whether `host` names a loopback, private, link-local or otherwise non-public address.

    Bright Data fetches pages from its own network, so such an address can't be reached anyway;
    refusing it early gives the model a clear reason instead of a vague failure.
    """
    if host == 'localhost' or host.endswith('.localhost') or host.endswith('.local') or host.endswith('.internal'):
        return True
    try:
        address = ipaddress.ip_address(host.strip('[]'))
    except ValueError:
        # Shorthand IPv4 forms that resolvers accept, such as `127.1`, `2130706433` or `0x7f000001`.
        if not _IPV4_SHORTHAND.match(host):
            return False
        try:
            address = ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError:
            return False
    return not address.is_global
