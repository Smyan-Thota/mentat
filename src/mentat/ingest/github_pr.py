"""Optional GitHub PR review, discussion, and inline comment collector via `gh` CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

PAGE = "pageInfo{hasNextPage endCursor}"
COMMENT = "id author{login} body createdAt updatedAt url"
REVIEW = "id author{login} body submittedAt state url commit{oid}"
INLINE = COMMENT + " path line originalLine replyTo{id} outdated"
THREAD = "id isResolved isOutdated comments(first:100){nodes{" + INLINE + "} " + PAGE + "}"
FIELDS = {"comments": COMMENT, "reviews": REVIEW, "reviewThreads": THREAD}


def _gh_api(args: list[str]) -> dict | list:
    for attempt in range(3):
        try:
            out = subprocess.check_output(["gh", "api", *args], stderr=subprocess.PIPE)
            return json.loads(out)
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def _graphql(query: str, variables: dict[str, str]) -> dict:
    args = ["graphql", "-f", f"query={query}"]
    for k, v in variables.items():
        args.extend(["-f", f"{k}={v}"])
    data = _gh_api(args)
    if not isinstance(data, dict) or data.get("errors"):
        raise RuntimeError("GitHub GraphQL returned errors")
    return data["data"]


def _complete_connection(node_id: str, typename: str, name: str, fields: str, page: dict) -> list[dict]:
    out = list(page["nodes"])
    while page["pageInfo"]["hasNextPage"]:
        q = (
            f"query($id:ID!,$after:String!){{node(id:$id){{... on {typename}{{"
            f"{name}(first:100,after:$after){{nodes{{{fields}}} {PAGE}}}}}}}}}"
        )
        page = _graphql(q, {"id": node_id, "after": page["pageInfo"]["endCursor"]})["node"][name]
        out.extend(page["nodes"])
    return out


def _write_atomic_text(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(data)
        tmp_name = tmp.name
    os.replace(tmp_name, path)


def sync_github_prs(repos: list[str], imports_dir: Path, cache_dir: Path) -> int:
    """Fetch PR discussions, reviews, and inline comments for configured `owner/repo` slugs."""
    if not repos:
        return 0
    records: list[dict] = []
    for slug in repos:
        repo_cache = cache_dir / slug.replace("/", "__")
        repo_cache.mkdir(parents=True, exist_ok=True)
        selected: dict[int, dict] = {}
        for qualifier in ("involves:@me", "reviewed-by:@me"):
            pages = _gh_api(
                ["-X", "GET", "search/issues", "-f", f"q=repo:{slug} is:pr {qualifier}", "-F", "per_page=100", "--paginate", "--slurp"]
            )
            for page in pages:
                for item in page.get("items", []):
                    selected[item["number"]] = item
        issues = list(selected.values())
        changed = [
            item
            for item in issues
            if not (repo_cache / f"{item['number']}.json").is_file()
            or json.loads((repo_cache / f"{item['number']}.json").read_text())["updatedAt"] != item["updated_at"]
        ]
        selection = " ".join(f"{name}(first:100){{nodes{{{fields}}} {PAGE}}}" for name, fields in FIELDS.items())
        for offset in range(0, len(changed), 10):
            ids = [x["node_id"] for x in changed[offset : offset + 10]]
            q = (
                f"query{{nodes(ids:{json.dumps(ids)}){{... on PullRequest{{"
                f"id number title body url author{{login}} updatedAt state mergedAt headRefOid {selection}}}}}}}"
            )
            for pr in _graphql(q, {})["nodes"]:
                if not pr:
                    continue
                for name, fields in FIELDS.items():
                    pr[name] = _complete_connection(pr["id"], "PullRequest", name, fields, pr[name])
                _write_atomic_text(repo_cache / f"{pr['number']}.json", json.dumps(pr))

        for path in sorted(repo_cache.glob("*.json")):
            pr = json.loads(path.read_text(encoding="utf-8"))
            label = f"{slug}#{pr['number']}"
            if pr.get("body"):
                records.append({
                    "source": "pr-history",
                    "source_id": label,
                    "title": f"{label} {pr['title']}",
                    "text": pr["body"],
                    "url": pr["url"],
                    "updated_at": pr["updatedAt"],
                })
            for comment in pr.get("comments", []):
                if comment.get("body"):
                    author = (comment.get("author") or {}).get("login") or "unknown"
                    records.append({
                        "source": "pr-discussion",
                        "source_id": f"{label}/c/{comment['id']}",
                        "title": f"{label} comment by {author}",
                        "text": comment["body"],
                        "url": comment["url"],
                        "updated_at": comment.get("updatedAt") or comment["createdAt"],
                    })
            for review in pr.get("reviews", []):
                if review.get("body"):
                    author = (review.get("author") or {}).get("login") or "unknown"
                    records.append({
                        "source": "pr-review",
                        "source_id": f"{label}/r/{review['id']}",
                        "title": f"{label} {review.get('state', '')} review by {author}",
                        "text": review["body"],
                        "url": review["url"],
                        "updated_at": review["submittedAt"],
                    })
            for thread in pr.get("reviewThreads", []):
                for item in thread.get("comments", {}).get("nodes", []):
                    if item.get("body"):
                        author = (item.get("author") or {}).get("login") or "unknown"
                        loc = f"{item.get('path', '')}:{item.get('line') or item.get('originalLine') or ''}"
                        records.append({
                            "source": "pr-inline",
                            "source_id": f"{label}/i/{item['id']}",
                            "title": f"{label} {loc} ({author})",
                            "text": item["body"],
                            "url": item["url"],
                            "updated_at": item.get("updatedAt") or item["createdAt"],
                        })

    out_path = imports_dir / "github-reviews.jsonl"
    _write_atomic_text(out_path, "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""))
    return len(records)
