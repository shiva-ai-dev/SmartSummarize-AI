import ipaddress
import re
import socket
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from modules.text_processor import clean_text

MAX_RESPONSE_BYTES = 10 * 1024 * 1024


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


def extract_article_from_url(url: str) -> tuple[str, str, str]:
    """
    Scrape main article text and title from a web URL using BeautifulSoup.
    Returns (article_title, article_text, source_domain).
    """
    url = _validate_public_url(url)

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=(5, 15), stream=True)
        response.raise_for_status()
        content_length = int(response.headers.get("content-length", 0))
        if content_length > MAX_RESPONSE_BYTES:
            raise ValueError("The webpage is too large to process safely.")
        body = response.raw.read(MAX_RESPONSE_BYTES + 1)
        if len(body) > MAX_RESPONSE_BYTES:
            raise ValueError("The webpage is too large to process safely.")
        response_text = body.decode(response.encoding or "utf-8", errors="replace")
    except requests.exceptions.MissingSchema:
        raise ValueError("Invalid URL format. Please include http:// or https://")
    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response else "Unknown"
        raise ValueError(f"Website returned HTTP error {status_code}. URL may be invalid or inaccessible.")
    except requests.exceptions.Timeout:
        raise ValueError("The website request timed out. Please try another URL.")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"Could not connect to URL. Error: {str(e)}")

    soup = BeautifulSoup(response_text, "html.parser")

    # Extract domain for citation
    domain_match = re.search(r"https?://(?:www\.)?([^/]+)", url)
    source_domain = domain_match.group(1) if domain_match else url

    # Remove unwanted tags (nav, footer, ads, scripts, styles)
    for unwanted in soup(["nav", "footer", "script", "style", "aside", "header", "form", "iframe"]):
        unwanted.decompose()

    # Try to find main article title
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text().strip()
    else:
        title = "Web Article Summary"

    # Try to find main article content container
    article_tag = soup.find("article") or soup.find("main") or soup.find("div", class_=re.compile("content|article|body|post", re.I))

    if article_tag:
        paragraphs = article_tag.find_all("p")
    else:
        paragraphs = soup.find_all("p")

    text_parts = [p.get_text().strip() for p in paragraphs if len(p.get_text().strip()) > 20]

    if not text_parts:
        # Fallback to all body text if paragraphs were too short or missing
        body_text = soup.get_text(separator="\n")
        cleaned_text = clean_text(body_text)
    else:
        cleaned_text = clean_text("\n\n".join(text_parts))

    if len(cleaned_text.split()) < 20:
        raise ValueError(
            "Could not extract sufficient article text from this URL. "
            "The site may be blocked, require login, or rely heavily on JavaScript."
        )

    return title, cleaned_text, source_domain
