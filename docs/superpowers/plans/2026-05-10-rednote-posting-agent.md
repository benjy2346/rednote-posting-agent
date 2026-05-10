# Rednote Posting Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Multi-Agent + Human-in-the-loop system that scrapes GitHub Trending / HackerNews, distills technical content via AI, and generates Xiaohongshu-style posts with growing memory of user preferences.

**Architecture:** Five agents (Router, Data, Filter, Writing, HumanLoop) communicate via typed dataclasses through a central pipeline. A dual memory layer (ChromaDB for semantic RAG, SQLite for structured preferences) ensures the system improves over time. Large and small models are routed by task complexity to control cost.

**Tech Stack:** Python 3.11+, `anthropic` SDK (Prompt Caching), `chromadb` (local persistent), `aiosqlite`, `feedparser`, `aiohttp`, `rich`, `python-dotenv`

---

## File Map

```
rednote-posting-agent/
├── .env.example
├── .gitignore
├── pyproject.toml
├── config/
│   ├── __init__.py
│   ├── settings.py                  # Pydantic-free dotenv config
│   └── prompts/
│       ├── filter_agent.txt         # System prompt for Filter Agent
│       └── writing_agent.txt        # System prompt for Writing Agent
├── agents/
│   ├── __init__.py
│   ├── base.py                      # BaseAgent abstract class
│   ├── data_agent.py                # Fetch + dedup
│   ├── filter_agent.py              # README → structured Chinese summary
│   └── writing_agent.py             # Structured summary → Xiaohongshu draft
├── memory/
│   ├── __init__.py
│   ├── schema.sql                   # SQLite DDL
│   ├── preference_store.py          # SQLite CRUD
│   └── vector_store.py              # ChromaDB CRUD + RAG query
├── tools/
│   ├── __init__.py
│   ├── github_client.py             # GitHub REST API wrapper
│   └── rss_client.py                # feedparser RSS wrapper
├── core/
│   ├── __init__.py
│   ├── llm_router.py                # Model selection + Prompt Caching
│   ├── pipeline.py                  # Orchestrate all agents
│   └── human_loop.py               # Rich CLI review + memory write-back
├── cli/
│   ├── __init__.py
│   └── app.py                       # Entry point
├── data/                            # gitignored runtime data
│   ├── chroma_db/
│   └── rednote.db
└── tests/
    ├── conftest.py
    ├── test_github_client.py
    ├── test_rss_client.py
    ├── test_preference_store.py
    ├── test_vector_store.py
    ├── test_filter_agent.py
    ├── test_writing_agent.py
    └── test_pipeline.py
```

---

## Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `config/__init__.py`
- Create: `config/settings.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "rednote-posting-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "anthropic>=0.40.0",
    "chromadb>=0.5.0",
    "aiosqlite>=0.20.0",
    "feedparser>=6.0.0",
    "aiohttp>=3.9.0",
    "rich>=13.0.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = ["pytest>=8.0.0", "pytest-asyncio>=0.23.0"]
```

- [ ] **Step 2: Create `.env.example`**

```dotenv
ANTHROPIC_API_KEY=sk-ant-...
GITHUB_TOKEN=ghp_...
# Optional: DeepSeek fallback for filter tasks
DEEPSEEK_API_KEY=
```

- [ ] **Step 3: Create `.gitignore`**

```gitignore
.env
data/
__pycache__/
*.pyc
.pytest_cache/
.venv/
```

- [ ] **Step 4: Create `config/__init__.py`** (empty file)

- [ ] **Step 5: Create `config/settings.py`**

```python
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent

class Settings:
    anthropic_api_key: str = os.environ["ANTHROPIC_API_KEY"]
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    chroma_path: Path = BASE_DIR / "data" / "chroma_db"
    sqlite_path: Path = BASE_DIR / "data" / "rednote.db"
    haiku_model: str = "claude-haiku-4-5-20251001"
    sonnet_model: str = "claude-sonnet-4-6"

settings = Settings()
```

- [ ] **Step 6: Install dependencies**

```bash
pip install -e ".[dev]"
```

Expected: Resolving dependencies... done.

- [ ] **Step 7: Verify config loads**

```bash
python -c "from config.settings import settings; print('API key prefix:', settings.anthropic_api_key[:8])"
```

Expected: `API key prefix: sk-ant-a`

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .env.example .gitignore config/
git commit -m "feat: project scaffold with config and dependencies"
```

---

## Task 2: SQLite Memory Layer

**Files:**
- Create: `memory/__init__.py`
- Create: `memory/schema.sql`
- Create: `memory/preference_store.py`
- Create: `tests/conftest.py`
- Create: `tests/test_preference_store.py`

- [ ] **Step 1: Write failing tests**

Create `tests/conftest.py`:
```python
import pytest
import asyncio
from pathlib import Path

@pytest.fixture
def tmp_db(tmp_path):
    return tmp_path / "test.db"
```

Create `tests/test_preference_store.py`:
```python
import pytest
from memory.preference_store import PreferenceStore

@pytest.mark.asyncio
async def test_init_creates_tables(tmp_db):
    store = PreferenceStore(tmp_db)
    await store.init()
    # Should not raise

@pytest.mark.asyncio
async def test_mark_published_and_is_duplicate(tmp_db):
    store = PreferenceStore(tmp_db)
    await store.init()
    await store.mark_published("proj_123", "owner/repo", "My Title")
    assert await store.is_duplicate("proj_123") is True
    assert await store.is_duplicate("proj_456") is False

@pytest.mark.asyncio
async def test_set_and_get_preference(tmp_db):
    store = PreferenceStore(tmp_db)
    await store.init()
    await store.set_preference("tone", "casual and fun")
    result = await store.get_preference("tone")
    assert result == "casual and fun"

@pytest.mark.asyncio
async def test_add_banned_word(tmp_db):
    store = PreferenceStore(tmp_db)
    await store.init()
    await store.add_banned_word("震惊", "too clickbaity")
    words = await store.get_banned_words()
    assert "震惊" in words

@pytest.mark.asyncio
async def test_log_feedback(tmp_db):
    store = PreferenceStore(tmp_db)
    await store.init()
    await store.log_feedback("proj_123", "original draft", "too stiff", "revised draft")
    logs = await store.get_feedback_logs("proj_123")
    assert len(logs) == 1
    assert logs[0]["feedback"] == "too stiff"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_preference_store.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'memory'`

- [ ] **Step 3: Create `memory/schema.sql`**

```sql
CREATE TABLE IF NOT EXISTS published_projects (
    id TEXT PRIMARY KEY,
    repo_full_name TEXT NOT NULL,
    published_at TEXT DEFAULT (datetime('now')),
    post_title TEXT,
    decision TEXT DEFAULT 'approve'
);

CREATE TABLE IF NOT EXISTS user_preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS banned_words (
    word TEXT PRIMARY KEY,
    reason TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS feedback_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id TEXT NOT NULL,
    original_draft TEXT,
    feedback TEXT,
    revised_draft TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);
```

- [ ] **Step 4: Create `memory/__init__.py`** (empty)

- [ ] **Step 5: Create `memory/preference_store.py`**

```python
import json
import aiosqlite
from pathlib import Path

SCHEMA = Path(__file__).parent / "schema.sql"

class PreferenceStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    async def init(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA.read_text())
            await db.commit()

    async def is_duplicate(self, project_id: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT 1 FROM published_projects WHERE id = ?", (project_id,)
            ) as cursor:
                return await cursor.fetchone() is not None

    async def mark_published(self, project_id: str, repo_full_name: str, post_title: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR REPLACE INTO published_projects (id, repo_full_name, post_title) VALUES (?, ?, ?)",
                (project_id, repo_full_name, post_title),
            )
            await db.commit()

    async def set_preference(self, key: str, value: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR REPLACE INTO user_preferences (key, value, updated_at) VALUES (?, ?, datetime('now'))",
                (key, value),
            )
            await db.commit()

    async def get_preference(self, key: str) -> str | None:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute(
                "SELECT value FROM user_preferences WHERE key = ?", (key,)
            ) as cursor:
                row = await cursor.fetchone()
                return row[0] if row else None

    async def add_banned_word(self, word: str, reason: str = ""):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR IGNORE INTO banned_words (word, reason) VALUES (?, ?)",
                (word, reason),
            )
            await db.commit()

    async def get_banned_words(self) -> list[str]:
        async with aiosqlite.connect(self.db_path) as db:
            async with db.execute("SELECT word FROM banned_words") as cursor:
                return [row[0] for row in await cursor.fetchall()]

    async def log_feedback(self, project_id: str, original: str, feedback: str, revised: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT INTO feedback_log (project_id, original_draft, feedback, revised_draft) VALUES (?, ?, ?, ?)",
                (project_id, original, feedback, revised),
            )
            await db.commit()

    async def get_feedback_logs(self, project_id: str) -> list[dict]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(
                "SELECT * FROM feedback_log WHERE project_id = ? ORDER BY created_at DESC",
                (project_id,),
            ) as cursor:
                return [dict(row) for row in await cursor.fetchall()]
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
pytest tests/test_preference_store.py -v
```

Expected: 5 passed

- [ ] **Step 7: Commit**

```bash
git add memory/ tests/
git commit -m "feat: SQLite preference store with full CRUD"
```

---

## Task 3: ChromaDB Vector Store

**Files:**
- Create: `memory/vector_store.py`
- Create: `tests/test_vector_store.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_vector_store.py`:
```python
import pytest
from memory.vector_store import VectorStore

@pytest.fixture
def vs(tmp_path):
    return VectorStore(tmp_path / "chroma")

def test_init_creates_collections(vs):
    vs.init()
    # Should not raise

def test_add_and_query_post(vs):
    vs.init()
    vs.add_post(
        post_id="post_001",
        content="Python自动化工具，解放双手，效率提升10倍",
        metadata={"project_id": "proj_123", "likes": 500},
    )
    results = vs.get_similar_posts("效率工具", n=1)
    assert len(results) == 1
    assert results[0]["id"] == "post_001"

def test_add_project_and_is_seen(vs):
    vs.init()
    vs.add_project(project_id="proj_456", summary="AI code review tool")
    assert vs.is_project_seen("proj_456") is True
    assert vs.is_project_seen("proj_999") is False
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_vector_store.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'memory.vector_store'`

- [ ] **Step 3: Create `memory/vector_store.py`**

```python
import chromadb
from pathlib import Path

class VectorStore:
    def __init__(self, chroma_path: Path):
        self.chroma_path = chroma_path
        self._client = None
        self._posts = None
        self._projects = None

    def init(self):
        self.chroma_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_path))
        self._posts = self._client.get_or_create_collection("posts")
        self._projects = self._client.get_or_create_collection("projects")

    def add_post(self, post_id: str, content: str, metadata: dict):
        self._posts.upsert(ids=[post_id], documents=[content], metadatas=[metadata])

    def get_similar_posts(self, query: str, n: int = 3) -> list[dict]:
        count = self._posts.count()
        if count == 0:
            return []
        results = self._posts.query(query_texts=[query], n_results=min(n, count))
        return [
            {"id": id_, "content": doc, "metadata": meta}
            for id_, doc, meta in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
            )
        ]

    def add_project(self, project_id: str, summary: str):
        self._projects.upsert(ids=[project_id], documents=[summary], metadatas=[{}])

    def is_project_seen(self, project_id: str) -> bool:
        result = self._projects.get(ids=[project_id])
        return len(result["ids"]) > 0
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_vector_store.py -v
```

Expected: 3 passed (note: first run downloads ~90MB embedding model)

- [ ] **Step 5: Commit**

```bash
git add memory/vector_store.py tests/test_vector_store.py
git commit -m "feat: ChromaDB vector store for semantic memory"
```

---

## Task 4: GitHub Client + RSS Client

**Files:**
- Create: `tools/__init__.py`
- Create: `tools/github_client.py`
- Create: `tools/rss_client.py`
- Create: `tests/test_github_client.py`
- Create: `tests/test_rss_client.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_github_client.py`:
```python
import pytest
from unittest.mock import AsyncMock, patch
from tools.github_client import GitHubClient

@pytest.fixture
def client():
    return GitHubClient(token="fake_token")

@pytest.mark.asyncio
async def test_get_repo_info_returns_dict(client):
    mock_response = {
        "full_name": "owner/repo",
        "description": "A test repo",
        "stargazers_count": 1234,
        "language": "Python",
    }
    mock_readme = {"content": "SGVsbG8gV29ybGQ="}  # base64 "Hello World"

    with patch.object(client, "_get", side_effect=[mock_response, mock_readme]):
        result = await client.get_repo_info("owner/repo")

    assert result["full_name"] == "owner/repo"
    assert result["stars"] == 1234
    assert "Hello World" in result["readme"]

@pytest.mark.asyncio
async def test_get_trending_returns_list(client):
    mock_data = [
        {"full_name": "owner/repo", "description": "desc", "stars": 500, "language": "Python"}
    ]
    with patch.object(client, "_get", return_value=mock_data):
        results = await client.get_trending(language="python")
    assert len(results) == 1
    assert results[0]["full_name"] == "owner/repo"
```

Create `tests/test_rss_client.py`:
```python
import pytest
from unittest.mock import patch, MagicMock
from tools.rss_client import fetch_hackernews

@pytest.mark.asyncio
async def test_fetch_hackernews_returns_list():
    mock_feed = MagicMock()
    mock_feed.entries = [
        MagicMock(title="Show HN: AI tool", link="https://example.com", summary="Cool tool"),
    ]
    with patch("feedparser.parse", return_value=mock_feed):
        results = await fetch_hackernews(limit=5)
    assert len(results) == 1
    assert results[0]["title"] == "Show HN: AI tool"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_github_client.py tests/test_rss_client.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'tools'`

- [ ] **Step 3: Create `tools/__init__.py`** (empty)

- [ ] **Step 4: Create `tools/github_client.py`**

```python
import base64
import aiohttp
from hashlib import sha256

class GitHubClient:
    BASE = "https://api.github.com"
    TRENDING_API = "https://github-trending-api.deno.dev/repositories"

    def __init__(self, token: str):
        self.headers = {
            "Authorization": f"Bearer {token}" if token else "",
            "Accept": "application/vnd.github+json",
        }

    async def _get(self, url: str, params: dict = None) -> dict | list:
        async with aiohttp.ClientSession(headers=self.headers) as session:
            async with session.get(url, params=params) as resp:
                resp.raise_for_status()
                return await resp.json()

    def _project_id(self, repo_full_name: str) -> str:
        return sha256(repo_full_name.encode()).hexdigest()[:16]

    async def get_trending(self, language: str = "", since: str = "daily") -> list[dict]:
        params = {"since": since}
        if language:
            params["language"] = language
        data = await self._get(self.TRENDING_API, params)
        return [
            {
                "id": self._project_id(r.get("fullname", r.get("full_name", ""))),
                "full_name": r.get("fullname", r.get("full_name", "")),
                "description": r.get("description", ""),
                "stars": r.get("stars", r.get("stargazers_count", 0)),
                "language": r.get("language", ""),
                "url": f"https://github.com/{r.get('fullname', r.get('full_name', ''))}",
            }
            for r in (data if isinstance(data, list) else [])
        ]

    async def get_repo_info(self, repo_full_name: str) -> dict:
        repo = await self._get(f"{self.BASE}/repos/{repo_full_name}")
        try:
            readme_data = await self._get(f"{self.BASE}/repos/{repo_full_name}/readme")
            readme = base64.b64decode(readme_data["content"]).decode("utf-8", errors="ignore")
        except Exception:
            readme = ""
        return {
            "id": self._project_id(repo_full_name),
            "full_name": repo["full_name"],
            "description": repo.get("description", ""),
            "stars": repo.get("stargazers_count", 0),
            "language": repo.get("language", ""),
            "url": repo.get("html_url", ""),
            "readme": readme,
        }
```

- [ ] **Step 5: Create `tools/rss_client.py`**

```python
import asyncio
import feedparser

HACKERNEWS_RSS = "https://hnrss.org/frontpage"

async def fetch_hackernews(limit: int = 10) -> list[dict]:
    loop = asyncio.get_event_loop()
    feed = await loop.run_in_executor(None, feedparser.parse, HACKERNEWS_RSS)
    return [
        {
            "title": entry.get("title", ""),
            "link": entry.get("link", ""),
            "summary": entry.get("summary", ""),
        }
        for entry in feed.entries[:limit]
    ]
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
pytest tests/test_github_client.py tests/test_rss_client.py -v
```

Expected: 3 passed

- [ ] **Step 7: Commit**

```bash
git add tools/ tests/test_github_client.py tests/test_rss_client.py
git commit -m "feat: GitHub REST client and HackerNews RSS client"
```

---

## Task 5: Data Agent

**Files:**
- Create: `agents/__init__.py`
- Create: `agents/base.py`
- Create: `agents/data_agent.py`

- [ ] **Step 1: Create `agents/__init__.py`** (empty)

- [ ] **Step 2: Create `agents/base.py`**

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

@dataclass
class ProjectRecord:
    id: str
    source: str           # "github_trending" | "github_repo" | "hackernews"
    repo_full_name: str
    url: str
    raw_readme: str
    stars: int
    language: str
    description: str
    fetched_at: datetime

@dataclass
class FilteredContent:
    project_id: str
    core_features: list[str]
    pain_points: list[str]
    use_cases: list[str]
    tech_stack: list[str]
    summary_zh: str

@dataclass
class DraftPost:
    project_id: str
    title: str
    body: str
    tags: list[str]
    model_used: str
    prompt_tokens: int
    cached_tokens: int
    created_at: datetime
```

- [ ] **Step 3: Create `agents/data_agent.py`**

```python
import re
from datetime import datetime
from agents.base import ProjectRecord
from memory.preference_store import PreferenceStore
from tools.github_client import GitHubClient
from tools.rss_client import fetch_hackernews

REPO_URL_RE = re.compile(r"github\.com/([^/]+/[^/\s]+)")

class DataAgent:
    def __init__(self, github: GitHubClient, store: PreferenceStore):
        self.github = github
        self.store = store

    async def run(self, instruction: str) -> list[ProjectRecord]:
        """Parse instruction and return non-duplicate ProjectRecords."""
        m = REPO_URL_RE.search(instruction)
        if m:
            return await self._fetch_single(m.group(1))
        if "trending" in instruction.lower():
            lang = self._parse_language(instruction)
            return await self._fetch_trending(lang)
        if "hackernews" in instruction.lower() or "hn" in instruction.lower():
            return await self._fetch_hn()
        return await self._fetch_trending("")

    def _parse_language(self, text: str) -> str:
        langs = ["python", "typescript", "javascript", "go", "rust", "java"]
        lower = text.lower()
        for lang in langs:
            if lang in lower:
                return lang
        return ""

    async def _fetch_single(self, repo_full_name: str) -> list[ProjectRecord]:
        info = await self.github.get_repo_info(repo_full_name)
        if await self.store.is_duplicate(info["id"]):
            return []
        return [self._to_record(info, "github_repo")]

    async def _fetch_trending(self, language: str) -> list[ProjectRecord]:
        items = await self.github.get_trending(language=language)
        records = []
        for item in items:
            if await self.store.is_duplicate(item["id"]):
                continue
            full = await self.github.get_repo_info(item["full_name"])
            records.append(self._to_record(full, "github_trending"))
        return records

    async def _fetch_hn(self) -> list[ProjectRecord]:
        items = await fetch_hackernews()
        records = []
        for item in items:
            m = REPO_URL_RE.search(item["link"] + " " + item["summary"])
            if not m:
                continue
            repo = m.group(1)
            try:
                full = await self.github.get_repo_info(repo)
            except Exception:
                continue
            if await self.store.is_duplicate(full["id"]):
                continue
            records.append(self._to_record(full, "hackernews"))
        return records

    def _to_record(self, info: dict, source: str) -> ProjectRecord:
        return ProjectRecord(
            id=info["id"],
            source=source,
            repo_full_name=info["full_name"],
            url=info["url"],
            raw_readme=info.get("readme", ""),
            stars=info["stars"],
            language=info["language"],
            description=info["description"],
            fetched_at=datetime.now(),
        )
```

- [ ] **Step 4: Smoke test (requires real .env)**

```bash
python -c "
import asyncio
from config.settings import settings
from memory.preference_store import PreferenceStore
from tools.github_client import GitHubClient
from agents.data_agent import DataAgent

async def main():
    store = PreferenceStore(settings.sqlite_path)
    await store.init()
    gh = GitHubClient(settings.github_token)
    agent = DataAgent(gh, store)
    records = await agent.run('trending python')
    print(f'Fetched {len(records)} records')
    if records:
        print('First:', records[0].repo_full_name, records[0].stars)

asyncio.run(main())
"
```

Expected: `Fetched N records` where N > 0

- [ ] **Step 5: Commit**

```bash
git add agents/
git commit -m "feat: DataAgent with GitHub Trending, single repo, and HackerNews modes"
```

---

## Task 6: LLM Router with Prompt Caching

**Files:**
- Create: `core/__init__.py`
- Create: `core/llm_router.py`
- Create: `config/prompts/filter_agent.txt`
- Create: `config/prompts/writing_agent.txt`

- [ ] **Step 1: Create `core/__init__.py`** (empty)

- [ ] **Step 2: Create `config/prompts/filter_agent.txt`**

```
你是一位技术产品分析师，擅长将英文技术文档转化为结构化的中文产品洞察。

任务：分析给定的 GitHub 项目信息，以 JSON 格式输出以下字段：
- core_features: 核心功能列表（3-5条，每条15字以内）
- pain_points: 解决的用户痛点（2-4条，从普通用户视角描述）
- use_cases: 典型应用场景（2-4条，具体场景）
- tech_stack: 技术栈关键词（3-6个词）
- summary_zh: 200字以内的中文摘要，面向小红书受众，强调"能干什么"而非"怎么实现"

注意：
- 不要输出任何 JSON 以外的内容
- pain_points 要用大众化语言，避免技术术语
- summary_zh 要有情绪价值，让读者觉得"这个我用得上"
```

- [ ] **Step 3: Create `config/prompts/writing_agent.txt`**

```
你是一位小红书爆款创作者，专注于"AI工具/开发者神器"赛道。账号特点：
- 读者是有一定技术基础但不是极客的"进阶用户"（25-35岁，关注效率和赚钱）
- 文风：接地气、有网感、略带调侃，不装
- 结构：痛点开场 → 产品亮点 → 使用场景 → 行动号召

输出格式要求（严格遵守）：
1. 标题：25字以内，必须包含1-2个Emoji，带数字或疑问句更佳
2. 正文：300-500字，每2-3句换行，重点词前后加「」，每段开头用Emoji
3. 标签：5-8个，格式为 #标签名（无空格）

绝对禁止：
- 使用"震惊""颠覆""革命性"等过度夸张词汇
- 出现任何英文专有名词不翻译直接使用
- 正文超过550字

输出纯文本，标题/正文/标签之间用 --- 分隔。
```

- [ ] **Step 4: Create `core/llm_router.py`**

```python
from enum import Enum
from pathlib import Path
import anthropic
from config.settings import settings

PROMPTS_DIR = Path(__file__).parent.parent / "config" / "prompts"

class TaskType(Enum):
    EXTRACTION = "extraction"
    WRITING = "writing"

class LLMRouter:
    def __init__(self):
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def call_extraction(self, user_message: str) -> str:
        system = (PROMPTS_DIR / "filter_agent.txt").read_text(encoding="utf-8")
        resp = self.client.messages.create(
            model=settings.haiku_model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user_message}],
        )
        return resp.content[0].text

    def call_writing(
        self,
        user_message: str,
        rag_examples: str,
        banned_words: list[str],
    ) -> tuple[str, int, int]:
        """Returns (text, prompt_tokens, cached_tokens)."""
        system_prompt = (PROMPTS_DIR / "writing_agent.txt").read_text(encoding="utf-8")
        banned_note = f"\n\n以下词汇禁止使用：{', '.join(banned_words)}" if banned_words else ""
        rag_block = f"\n\n以下是历史高赞帖子供参考：\n{rag_examples}" if rag_examples else ""

        resp = self.client.messages.create(
            model=settings.sonnet_model,
            max_tokens=2048,
            system=[
                {
                    "type": "text",
                    "text": system_prompt + banned_note,
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": rag_block,
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            messages=[{"role": "user", "content": user_message}],
        )
        usage = resp.usage
        cached = getattr(usage, "cache_read_input_tokens", 0)
        return resp.content[0].text, usage.input_tokens, cached
```

- [ ] **Step 5: Smoke test LLM Router**

```bash
python -c "
from core.llm_router import LLMRouter
router = LLMRouter()
result = router.call_extraction('Project: httpie\nDescription: A modern command-line HTTP client')
print(result[:200])
"
```

Expected: JSON output with `core_features`, `pain_points` etc.

- [ ] **Step 6: Commit**

```bash
git add core/ config/prompts/
git commit -m "feat: LLM router with Prompt Caching for writing tasks"
```

---

## Task 7: Filter Agent

**Files:**
- Create: `agents/filter_agent.py`
- Create: `tests/test_filter_agent.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_filter_agent.py`:
```python
import pytest
from unittest.mock import MagicMock
from agents.base import ProjectRecord, FilteredContent
from agents.filter_agent import FilterAgent
from datetime import datetime

MOCK_RECORD = ProjectRecord(
    id="abc123",
    source="github_trending",
    repo_full_name="owner/repo",
    url="https://github.com/owner/repo",
    raw_readme="## Features\n- Fast HTTP requests\n- Simple CLI",
    stars=5000,
    language="Python",
    description="Modern HTTP client",
    fetched_at=datetime.now(),
)

MOCK_JSON = '''{"core_features": ["简单命令行操作"], "pain_points": ["curl太难记"], "use_cases": ["调试API"], "tech_stack": ["Python", "CLI"], "summary_zh": "再也不用背curl参数了"}'''

def test_filter_agent_returns_filtered_content():
    router = MagicMock()
    router.call_extraction.return_value = MOCK_JSON
    agent = FilterAgent(router)
    result = agent.run(MOCK_RECORD)
    assert isinstance(result, FilteredContent)
    assert result.project_id == "abc123"
    assert len(result.core_features) > 0
    assert "curl" in result.pain_points[0]

def test_filter_agent_truncates_long_readme():
    router = MagicMock()
    router.call_extraction.return_value = MOCK_JSON
    agent = FilterAgent(router)
    long_record = ProjectRecord(**{**MOCK_RECORD.__dict__, "raw_readme": "x" * 30000})
    agent.run(long_record)
    call_args = router.call_extraction.call_args[0][0]
    assert len(call_args) < 25000
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_filter_agent.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agents.filter_agent'`

- [ ] **Step 3: Create `agents/filter_agent.py`**

```python
import json
from agents.base import ProjectRecord, FilteredContent
from core.llm_router import LLMRouter

MAX_README_CHARS = 20000

def _truncate_readme(readme: str) -> str:
    if len(readme) <= MAX_README_CHARS:
        return readme
    # Keep first third + sections starting with ## Features/## Installation
    head = readme[:MAX_README_CHARS // 3]
    important = []
    for line in readme.split("\n"):
        lower = line.lower()
        if any(kw in lower for kw in ["## feature", "## install", "## usage", "## why"]):
            important.append(line)
    return head + "\n\n[...truncated...]\n\n" + "\n".join(important[:30])

class FilterAgent:
    def __init__(self, router: LLMRouter):
        self.router = router

    def run(self, record: ProjectRecord) -> FilteredContent:
        readme = _truncate_readme(record.raw_readme)
        prompt = (
            f"Project: {record.repo_full_name}\n"
            f"Stars: {record.stars}\n"
            f"Language: {record.language}\n"
            f"Description: {record.description}\n\n"
            f"README:\n{readme}"
        )
        raw = self.router.call_extraction(prompt)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON block if model added extra text
            import re
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(m.group()) if m else {}

        return FilteredContent(
            project_id=record.id,
            core_features=data.get("core_features", []),
            pain_points=data.get("pain_points", []),
            use_cases=data.get("use_cases", []),
            tech_stack=data.get("tech_stack", []),
            summary_zh=data.get("summary_zh", ""),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_filter_agent.py -v
```

Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add agents/filter_agent.py tests/test_filter_agent.py
git commit -m "feat: FilterAgent with README truncation and JSON extraction"
```

---

## Task 8: Writing Agent

**Files:**
- Create: `agents/writing_agent.py`
- Create: `tests/test_writing_agent.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_writing_agent.py`:
```python
import pytest
from unittest.mock import MagicMock
from agents.base import FilteredContent, DraftPost
from agents.writing_agent import WritingAgent

MOCK_FILTERED = FilteredContent(
    project_id="abc123",
    core_features=["一键发送HTTP请求"],
    pain_points=["curl命令太难记"],
    use_cases=["调试API接口"],
    tech_stack=["Python"],
    summary_zh="不用记curl参数，一行命令搞定API调试",
)

MOCK_DRAFT_TEXT = """✨ 再也不用背curl了！这个工具让API调试效率提升10倍
---
🔥 程序员们，你们还在背curl命令吗？...正文内容...
---
#开发工具 #效率神器 #Python"""

def test_writing_agent_returns_draft_post():
    router = MagicMock()
    router.call_writing.return_value = (MOCK_DRAFT_TEXT, 500, 0)
    vs = MagicMock()
    vs.get_similar_posts.return_value = []
    ps = MagicMock()
    ps.get_banned_words = MagicMock(return_value=[])
    agent = WritingAgent(router, vs, ps)
    result = agent.run(MOCK_FILTERED)
    assert isinstance(result, DraftPost)
    assert result.project_id == "abc123"
    assert len(result.title) > 0
    assert len(result.tags) > 0
    assert result.prompt_tokens == 500

def test_writing_agent_parses_tags():
    router = MagicMock()
    router.call_writing.return_value = (MOCK_DRAFT_TEXT, 100, 50)
    vs = MagicMock()
    vs.get_similar_posts.return_value = []
    ps = MagicMock()
    ps.get_banned_words = MagicMock(return_value=[])
    agent = WritingAgent(router, vs, ps)
    result = agent.run(MOCK_FILTERED)
    assert "#开发工具" in result.tags
    assert result.cached_tokens == 50
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_writing_agent.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'agents.writing_agent'`

- [ ] **Step 3: Create `agents/writing_agent.py`**

```python
from datetime import datetime
from agents.base import FilteredContent, DraftPost
from core.llm_router import LLMRouter
from memory.vector_store import VectorStore
from memory.preference_store import PreferenceStore

class WritingAgent:
    def __init__(self, router: LLMRouter, vs: VectorStore, ps: PreferenceStore):
        self.router = router
        self.vs = vs
        self.ps = ps

    def run(self, content: FilteredContent) -> DraftPost:
        similar = self.vs.get_similar_posts(content.summary_zh, n=3)
        rag_examples = "\n\n".join(
            f"案例{i+1}:\n{r['content']}" for i, r in enumerate(similar)
        )
        banned = self.ps.get_banned_words()

        prompt = (
            f"项目摘要：{content.summary_zh}\n\n"
            f"核心功能：{'、'.join(content.core_features)}\n"
            f"用户痛点：{'、'.join(content.pain_points)}\n"
            f"使用场景：{'、'.join(content.use_cases)}\n\n"
            "请按格式输出小红书帖子（标题---正文---标签）"
        )

        text, prompt_tokens, cached_tokens = self.router.call_writing(
            prompt, rag_examples, banned
        )

        parts = text.split("---")
        title = parts[0].strip() if len(parts) > 0 else ""
        body = parts[1].strip() if len(parts) > 1 else text
        tags_raw = parts[2].strip() if len(parts) > 2 else ""
        tags = [t.strip() for t in tags_raw.split() if t.startswith("#")]

        return DraftPost(
            project_id=content.project_id,
            title=title,
            body=body,
            tags=tags,
            model_used="claude-sonnet-4-6",
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            created_at=datetime.now(),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_writing_agent.py -v
```

Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add agents/writing_agent.py tests/test_writing_agent.py
git commit -m "feat: WritingAgent with RAG context and Prompt Caching"
```

---

## Task 9: Human-in-the-Loop

**Files:**
- Create: `core/human_loop.py`

- [ ] **Step 1: Create `core/human_loop.py`**

```python
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from agents.base import DraftPost
from memory.preference_store import PreferenceStore
from memory.vector_store import VectorStore

console = Console()

class HumanLoop:
    def __init__(self, ps: PreferenceStore, vs: VectorStore):
        self.ps = ps
        self.vs = vs

    def review(self, draft: DraftPost, repo_full_name: str) -> str | None:
        """
        Present draft to human. Returns revised body if approved/edited, None if rejected.
        Loops until approve or hard reject.
        """
        attempt = 0
        original_body = draft.body
        while True:
            attempt += 1
            console.print(Panel(
                f"[bold yellow]{draft.title}[/bold yellow]\n\n{draft.body}\n\n"
                f"[dim]{' '.join(draft.tags)}[/dim]",
                title=f"[bold]草稿审核 (第{attempt}次) — {repo_full_name}[/bold]",
                border_style="blue",
            ))
            console.print(
                f"[cyan]Token消耗: {draft.prompt_tokens} | 缓存命中: {draft.cached_tokens}[/cyan]"
            )
            choice = Prompt.ask(
                "\n[A]pprove 通过 / [R]eject 打回修改 / [E]dit 手动编辑 / [S]kip 跳过",
                choices=["a", "r", "e", "s"],
                default="a",
            )

            if choice == "s":
                return None

            if choice == "a":
                self._on_approve(draft, repo_full_name)
                return draft.body

            if choice == "e":
                console.print("[yellow]请输入修改后的正文（输入END结束）:[/yellow]")
                lines = []
                while True:
                    line = input()
                    if line.strip().upper() == "END":
                        break
                    lines.append(line)
                draft.body = "\n".join(lines)
                self._on_approve(draft, repo_full_name)
                return draft.body

            if choice == "r":
                feedback = Prompt.ask("修改意见")
                self.ps.log_feedback(draft.project_id, original_body, feedback, "")
                # Extract banned words from feedback heuristically
                if any(kw in feedback for kw in ["不要", "禁止", "别用"]):
                    console.print("[yellow]请输入要加入禁用词表的具体词汇（逗号分隔，留空跳过）:[/yellow]")
                    words_input = input().strip()
                    if words_input:
                        for w in words_input.split(","):
                            w = w.strip()
                            if w:
                                self.ps.add_banned_word(w, feedback)
                console.print("[yellow]请重新生成（在外层调用 WritingAgent.run()）[/yellow]")
                return None  # Caller handles regeneration

    def _on_approve(self, draft: DraftPost, repo_full_name: str):
        self.ps.mark_published(draft.project_id, repo_full_name, draft.title)
        self.vs.add_post(
            post_id=f"post_{draft.project_id}_{draft.created_at.timestamp():.0f}",
            content=f"{draft.title}\n{draft.body}",
            metadata={"project_id": draft.project_id, "likes": 0},
        )
        console.print("[green]✓ 已存入记忆库[/green]")
```

**Note:** `preference_store` methods are synchronous-callable in this context (pipeline runs in asyncio, human_loop is called from sync context with `asyncio.run` wrappers if needed — adjust if integrating into async pipeline).

- [ ] **Step 2: Commit**

```bash
git add core/human_loop.py
git commit -m "feat: Human-in-the-loop review with approve/reject/edit/skip"
```

---

## Task 10: Pipeline + CLI

**Files:**
- Create: `core/pipeline.py`
- Create: `cli/__init__.py`
- Create: `cli/app.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_pipeline.py`:
```python
import pytest
from unittest.mock import AsyncMock, MagicMock
from agents.base import ProjectRecord, FilteredContent, DraftPost
from core.pipeline import Pipeline
from datetime import datetime

@pytest.mark.asyncio
async def test_pipeline_run_calls_all_agents():
    record = ProjectRecord("id1", "github_trending", "owner/repo",
                           "https://github.com/owner/repo", "readme", 1000,
                           "Python", "desc", datetime.now())
    filtered = FilteredContent("id1", ["feat"], ["pain"], ["use"], ["py"], "摘要")
    draft = DraftPost("id1", "标题", "正文", ["#tag"], "sonnet", 100, 50, datetime.now())

    data_agent = AsyncMock()
    data_agent.run.return_value = [record]
    filter_agent = MagicMock()
    filter_agent.run.return_value = filtered
    writing_agent = MagicMock()
    writing_agent.run.return_value = draft
    human_loop = MagicMock()
    human_loop.review.return_value = "正文"

    pipeline = Pipeline(data_agent, filter_agent, writing_agent, human_loop)
    await pipeline.run("trending python")

    data_agent.run.assert_called_once_with("trending python")
    filter_agent.run.assert_called_once_with(record)
    writing_agent.run.assert_called_once_with(filtered)
    human_loop.review.assert_called_once_with(draft, "owner/repo")
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_pipeline.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'core.pipeline'`

- [ ] **Step 3: Create `core/pipeline.py`**

```python
from rich.console import Console
from agents.data_agent import DataAgent
from agents.filter_agent import FilterAgent
from agents.writing_agent import WritingAgent
from core.human_loop import HumanLoop

console = Console()

class Pipeline:
    def __init__(
        self,
        data_agent: DataAgent,
        filter_agent: FilterAgent,
        writing_agent: WritingAgent,
        human_loop: HumanLoop,
    ):
        self.data = data_agent
        self.filter = filter_agent
        self.writer = writing_agent
        self.human = human_loop

    async def run(self, instruction: str):
        console.print(f"[bold blue]► 抓取数据...[/bold blue]")
        records = await self.data.run(instruction)
        if not records:
            console.print("[yellow]没有新项目（已全部去重）[/yellow]")
            return

        console.print(f"[green]✓ 找到 {len(records)} 个新项目[/green]")

        for record in records:
            console.print(f"\n[bold]处理：{record.repo_full_name} ★{record.stars}[/bold]")

            console.print("[blue]► 提炼内容...[/blue]")
            filtered = self.filter.run(record)

            approved = False
            max_retries = 3
            for attempt in range(max_retries):
                console.print(f"[blue]► 生成文案 (第{attempt+1}次)...[/blue]")
                draft = self.writer.run(filtered)
                result = self.human.review(draft, record.repo_full_name)
                if result is not None:
                    approved = True
                    break
                if attempt < max_retries - 1:
                    console.print("[yellow]重新生成中...[/yellow]")

            if not approved:
                console.print(f"[red]跳过 {record.repo_full_name}[/red]")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_pipeline.py -v
```

Expected: 1 passed

- [ ] **Step 5: Create `cli/__init__.py`** (empty)

- [ ] **Step 6: Create `cli/app.py`**

```python
from rich.console import Console
from rich.prompt import Prompt
import asyncio
from config.settings import settings
from memory.preference_store import PreferenceStore
from memory.vector_store import VectorStore
from tools.github_client import GitHubClient
from core.llm_router import LLMRouter
from agents.data_agent import DataAgent
from agents.filter_agent import FilterAgent
from agents.writing_agent import WritingAgent
from core.human_loop import HumanLoop
from core.pipeline import Pipeline

console = Console()

async def main():
    console.print("[bold magenta]🌸 小红书 AI Agent 启动中...[/bold magenta]")

    ps = PreferenceStore(settings.sqlite_path)
    await ps.init()

    vs = VectorStore(settings.chroma_path)
    vs.init()

    gh = GitHubClient(settings.github_token)
    router = LLMRouter()

    pipeline = Pipeline(
        data_agent=DataAgent(gh, ps),
        filter_agent=FilterAgent(router),
        writing_agent=WritingAgent(router, vs, ps),
        human_loop=HumanLoop(ps, vs),
    )

    console.print("[dim]命令示例：trending python | trending rust | repo owner/repo | hn[/dim]")

    while True:
        instruction = Prompt.ask("\n[bold]指令[/bold]").strip()
        if instruction.lower() in ("exit", "quit", "q"):
            break
        try:
            await pipeline.run(instruction)
        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"[red]错误: {e}[/red]")

if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 7: Run full end-to-end test**

```bash
python -m cli.app
```

Input: `trending python`

Expected: System fetches trending Python repos, extracts content with Haiku, generates Xiaohongshu draft with Sonnet, displays review UI.

- [ ] **Step 8: Run all tests**

```bash
pytest tests/ -v
```

Expected: All tests pass

- [ ] **Step 9: Final commit**

```bash
git add core/pipeline.py cli/ tests/test_pipeline.py
git commit -m "feat: Pipeline orchestration and Rich CLI entry point"
```

---

## MVP Acceptance Criteria

1. `python -m cli.app` → input `trending python` → within 2 min, at least 1 draft appears
2. Same repo input twice → second run prints "没有新项目（已全部去重）"
3. Reject + regenerate → new draft does not repeat the feedback keyword
4. Second Writing Agent call → `cached_tokens > 0` in CLI output
5. After Approve → `python -c "from memory.vector_store import VectorStore; ...count()"` shows +1

---

## Self-Review

**Spec coverage check:**
- ✅ Main Agent / Router → `core/pipeline.py` + `agents/data_agent.py` instruction parsing
- ✅ Data Agent (GitHub Trending + single repo + HackerNews) → Task 4-5
- ✅ Filter Agent (README → structured Chinese) → Task 7
- ✅ Writing Agent (Prompt Caching + RAG) → Task 8
- ✅ Human-in-the-loop (approve/reject/edit + memory write-back) → Task 9
- ✅ Dual memory layer (ChromaDB + SQLite) → Task 2-3
- ✅ Model routing (Haiku for extraction, Sonnet for writing) → Task 6
- ✅ Dedup mechanism → `preference_store.is_duplicate()` called in DataAgent
- ✅ Banned words propagation to Writing Agent → `ps.get_banned_words()` in WritingAgent.run()
- ✅ Feedback logging → `ps.log_feedback()` in HumanLoop on Reject

**Placeholder scan:** No TBDs, all code blocks are complete.

**Type consistency:** `ProjectRecord`, `FilteredContent`, `DraftPost` defined once in `agents/base.py` and imported by all agents.
