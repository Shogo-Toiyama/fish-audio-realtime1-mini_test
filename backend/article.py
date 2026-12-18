"""Fetch public HTML pages and extract readable text for research."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import aiohttp


class PublicResolver(aiohttp.abc.AbstractResolver):
    async def resolve(self, host, port=0, family=socket.AF_UNSPEC):
        addresses = await asyncio.get_running_loop().getaddrinfo(host, port, family=family, type=socket.SOCK_STREAM)
        results = []
        for address_family, _, protocol, _, address in addresses:
            ip = ipaddress.ip_address(address[0].split('%')[0])
            if not ip.is_global:
                raise ValueError("Article host resolves to a non-public address")
            results.append({"hostname": host, "host": str(ip), "port": address[1],
                            "family": address_family, "proto": protocol, "flags": socket.AI_NUMERICHOST})
        return results

    async def close(self):
        pass


class ArticleParser(HTMLParser):
    hidden_tags = {"script", "style", "nav", "footer", "aside", "form", "noscript", "svg", "head"}
    blocks = {"p", "div", "article", "section", "h1", "h2", "h3", "h4", "li", "br", "tr", "td", "pre"}
    clutter = re.compile(r"\b(?:ads?|advertisement|related|sidebar|share|newsletter|cookie-banner)\b", re.I)

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = []
        self.regions = []
        self.parts = {"article": [], "main": [], "page": []}

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.append(tag)
            return
        labels = f"{attributes.get('class', '')} {attributes.get('id', '')}"
        if tag in self.hidden_tags or (tag in self.blocks - {"br"} and self.clutter.search(labels)):
            self.hidden.append(tag)
            return
        if tag in ("article", "main"):
            self.regions.append(tag)
        if tag in self.blocks:
            self.handle_data("\n")

    def handle_endtag(self, tag):
        if self.hidden:
            if tag == self.hidden[-1]:
                self.hidden.pop()
            return
        if tag in self.regions:
            self.regions.remove(tag)

    def handle_data(self, data):
        if not self.hidden:
            self.parts["page"].append(data)
            for region in set(self.regions):
                self.parts[region].append(data)


def extract_html(html):
    parser = ArticleParser()
    parser.feed(html)
    parser.close()
    for parts in parser.parts.values():
        lines = "".join(parts).splitlines()
        text = "\n".join(line for part in lines if (line := " ".join(part.split())))
        if text:
            return text[:100000]
    return ""


async def fetch_article(url):
    connector = aiohttp.TCPConnector(resolver=PublicResolver(), use_dns_cache=False)
    async with aiohttp.ClientSession(connector=connector, trust_env=False) as session:
        async with asyncio.timeout(4):
            for _ in range(6):
                parsed = urlsplit(url)
                if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
                    raise ValueError("Invalid article URL")
                try:
                    ip = ipaddress.ip_address(parsed.hostname)
                except ValueError:
                    pass
                else:
                    if not ip.is_global:
                        raise ValueError("Non-public article address")
                async with session.get(url, allow_redirects=False) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        url = urljoin(url, response.headers["Location"])
                        continue
                    response.raise_for_status()
                    if response.content_type not in ("text/html", "application/xhtml+xml"):
                        raise ValueError("Unsupported article format")
                    body = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        body.extend(chunk)
                        if len(body) > 2 * 1024 * 1024:
                            raise ValueError("Article exceeds size limit")
                    text = await asyncio.to_thread(extract_html, bytes(body).decode(response.charset or "utf-8", errors="replace"))
                    return {"text": text, "final_url": url}
            raise ValueError("Too many redirects")
