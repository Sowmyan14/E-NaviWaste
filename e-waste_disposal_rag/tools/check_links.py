"""Weekly link check, run by a person. Requests each URL once, follows robots.txt, reports errors and
moved pages, and changes nothing. Pages it may not fetch are listed for a manual check."""
from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
import urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse

import yaml

USER_AGENT = "ewaste-rag-linkcheck/0.1 (weekly manual check)"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # report moved pages instead of following them


def collect_urls(data_dir: Path) -> list[tuple[str, str]]:
    """(record id, url) for every URL in sources.yaml and maker_links.yaml."""
    found = []
    for name, id_key in (("sources.yaml", "source_id"), ("maker_links.yaml", "id")):
        path = data_dir / name
        for record in (yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None) or []:
            if record.get("url"):
                found.append((record[id_key], record["url"]))
    return found


def check(url: str, robots: dict, timeout: float = 20.0) -> str:
    parts = urlparse(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in robots:
        parser = urllib.robotparser.RobotFileParser()
        try:
            request = urllib.request.Request(root + "/robots.txt", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as resp:  # a moved robots.txt is followed
                parser.parse(resp.read().decode("utf-8", "replace").splitlines())
        except urllib.error.HTTPError as exc:
            parser.parse([] if exc.code in (404, 410) else ["User-agent: *", "Disallow: /"])
        except (urllib.error.URLError, OSError, TimeoutError):
            parser.parse([])
        robots[root] = parser
    if not robots[root].can_fetch(USER_AGENT, url):
        return "MANUAL: robots.txt does not allow automated access"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as resp:
            return f"OK ({resp.status})"
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            return f"MOVED ({exc.code}) to {exc.headers.get('Location', '?')}; a person should re-read the page"
        return f"ERROR ({exc.code})"
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        return f"ERROR ({exc.__class__.__name__})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    parser.add_argument("--list", action="store_true", help="only list the URLs; make no requests")
    args = parser.parse_args(argv)
    by_url: dict[str, list[str]] = {}  # a URL shared by a source and a maker link is requested once
    for record_id, url in collect_urls(Path(args.data)):
        by_url.setdefault(url, []).append(record_id)
    robots: dict = {}
    problems = 0
    for url, record_ids in by_url.items():
        result = "(not requested)" if args.list else check(url, robots)
        problems += not result.startswith(("OK", "(not"))
        print(f"{','.join(record_ids)}\t{url}\t{result}")
    print(f"{len(by_url)} URLs, {problems} need a person's attention", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
