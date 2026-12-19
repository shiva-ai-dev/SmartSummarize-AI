from __future__ import annotations

import ipaddress
import re
import socket
from dataclasses import asdict, dataclass
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from modules.text_processor import clean_text

MAX_RESPONSE_BYTES = 10 * 1024 * 1024
MAX_REDIRECTS = 4
REQUEST_TIMEOUT = (5, 15)

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Boilerplate containers contribute navigation noise, not article content.
BOILERPLATE_PATTERN = re.compile(
    r"(?:^|[-_\s])(cookie|consent|gdpr|banner|advert|ad-|promo|newsletter|subscribe|"
    r"signup|sidebar|related|share|social|comment|popup|modal|breadcrumb|navbar|"
    r"menu|nav|footer|header|masthead|paywall)(?:$|[-_\s])",
    re.I,
)

MIN_ARTICLE_WORDS = 20


@dataclass
class Article:
    """Structured article payload used by the summarizer UI."""

    url: str
    title: str
    text: str
    domain: str
    description: str = ""
    site_name: str = ""
    author: str = ""
    published: str = ""
    word_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _validate_public_url(raw_url: str) -> str:
    value = raw_url.strip()
    if not value:
        raise ValueError("Please enter a website URL.")
    if not value.startswith(("http://", "https://")):
        value = "https://" + value
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a valid http:// or https:// URL.")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, None)
        for address in addresses:
            ip = ipaddress.ip_address(address[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError("Local and private network URLs are not allowed.")
    except socket.gaierror as exc:
        raise ValueError("The website domain could not be resolved.") from exc
    return value


def _decode_body(body: bytes, response: requests.Response) -> str:
    """Decode bytes using the response, then the HTML meta charset, then UTF-8."""
    encoding = response.encoding
    if not encoding or encoding.lower() == "iso-8859-1":
        match = re.search(rb'<meta[^>]+charset=["\']?([\w-]+)', body[:4096], re.I)
        if match:
            encoding = match.group(1).decode("ascii", "ignore")
    if encoding and encoding.lower() != "iso-8859-1":
        try:
            return body.decode(encoding, errors="replace")
        except LookupError:
            pass
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return body.decode("latin-1", errors="replace")


def _fetch_html(url: str) -> tuple[str, str]:
    """Fetch a page while validating every redirect hop against SSRF rules."""
    current = _validate_public_url(url)
    for _ in range(MAX_REDIRECTS + 1):
        response = requests.get(
            current,
            headers=REQUEST_HEADERS,
            timeout=REQUEST_TIMEOUT,
            stream=True,
            allow_redirects=False,
        )
        try:
            if response.is_redirect or response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("location")
                if not location:
                    raise ValueError("The website returned an invalid redirect.")
                current = _validate_public_url(urljoin(current, location))
                continue

            response.raise_for_status()
            declared_length = int(response.headers.get("content-length", 0) or 0)
            if declared_length > MAX_RESPONSE_BYTES:
                raise ValueError("The webpage is too large to process safely.")

            # iter_content decodes gzip/deflate, unlike raw.read on a stream.
            payload = bytearray()
            for piece in response.iter_content(chunk_size=64 * 1024):
                payload.extend(piece)
                if len(payload) > MAX_RESPONSE_BYTES:
                    raise ValueError("The webpage is too large to process safely.")
            return _decode_body(bytes(payload), response), current
        finally:
            response.close()
    raise ValueError("Too many redirects while loading this URL.")


def _meta(soup: BeautifulSoup, *names: str) -> str:
    for name in names:
        tag = soup.find("meta", attrs={"property": name}) or soup.find("meta", attrs={"name": name})
        if tag and tag.get("content"):
            value = tag["content"].strip()
            if value:
                return value
    return ""


def _clean_dom(soup: BeautifulSoup) -> None:
    for unwanted in soup(["script", "style", "noscript", "iframe", "form", "nav", "footer", "aside", "svg"]):
        unwanted.decompose()
    for element in soup.find_all(attrs={"class": BOILERPLATE_PATTERN}):
        element.decompose()
    for element in soup.find_all(attrs={"id": BOILERPLATE_PATTERN}):
        element.decompose()


def _extract_title(soup: BeautifulSoup, site_name: str) -> str:
    title = _meta(soup, "og:title", "twitter:title")
    if not title and soup.title and soup.title.string:
        title = soup.title.string
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    title = re.sub(r"\s+", " ", title or "").strip()
    if site_name:
        # Strip common "Article title - Site Name" suffixes for cleaner display.
        title = re.sub(rf"\s*[|\-–—:]\s*{re.escape(site_name)}\s*$", "", title, flags=re.I).strip()
    return title or "Web Article Summary"


def _article_container(soup: BeautifulSoup):
    container = (
        soup.find(attrs={"itemprop": "articleBody"})
        or soup.find("article")
        or soup.find("main")
        or soup.find("div", class_=re.compile("content|article|body|post|entry", re.I))
    )
    return container


def _extract_paragraphs(container) -> list[str]:
    if container is None:
        return []
    paragraphs = []
    for node in container.find_all("p"):
        text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
        if len(text) >= 40:
            paragraphs.append(text)
    if not paragraphs:
        # Some sites wrap prose in divs instead of paragraphs.
        for node in container.find_all("div"):
            text = re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()
            if len(text) >= 120:
                paragraphs.append(text)
    return paragraphs


def _extract_article_text(soup: BeautifulSoup) -> str:
    container = _article_container(soup)
    paragraphs = _extract_paragraphs(container)
    if paragraphs:
        return clean_text("\n\n".join(paragraphs))

    fallback = clean_text(soup.get_text(separator="\n"))
    return re.sub(r"\n{3,}", "\n\n", fallback).strip()


def extract_article(url: str) -> Article:
    """Scrape an article with redirect validation and structured metadata."""
    try:
        final_url, html = _fetch_html(url)
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response else "Unknown"
        raise ValueError(f"Website returned HTTP error {status}. URL may be invalid or inaccessible.")
    except requests.exceptions.Timeout as exc:
        raise ValueError("The website request timed out. Please try another URL.") from exc
    except requests.exceptions.MissingSchema as exc:
        raise ValueError("Invalid URL format. Please include http:// or https://") from exc
    except ValueError:
        raise
    except requests.exceptions.RequestException as exc:
        raise ValueError(f"Could not connect to URL. Error: {exc}") from exc

    soup = BeautifulSoup(html, "html.parser")
    site_name = _meta(soup, "og:site_name")
    title = _extract_title(soup, site_name)
    description = _meta(soup, "og:description", "twitter:description", "description")
    author = _meta(soup, "author", "article:author", "twitter:creator")
    published = _meta(soup, "article:published_time", "datePublished", "og:updated_time")

    _clean_dom(soup)
    text = _extract_article_text(soup)

    if len(text.split()) < MIN_ARTICLE_WORDS:
        raise ValueError(
            "Could not extract sufficient article text from this URL. "
            "The site may be blocked, require login, or rely heavily on JavaScript."
        )

    parsed = urlparse(final_url)
    domain = parsed.hostname or final_url
    return Article(
        url=final_url,
        title=title,
        text=text,
        domain=domain.removeprefix("www."),
        description=re.sub(r"\s+", " ", description).strip(),
        site_name=site_name,
        author=author,
        published=published,
        word_count=len(text.split()),
    )


def extract_article_from_url(url: str) -> tuple[str, str, str]:
    """Backward-compatible wrapper returning (title, text, domain)."""
    article = extract_article(url)
    return article.title, article.text, article.domain
