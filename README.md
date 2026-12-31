# Lead Enricher

An autonomous lead-enrichment agent. Give it company domains; it browses each site in headless Chromium,
compresses every page through a deterministic two-pass DOM pipeline, lets Claude or Gemini drive a **bounded**
tool-calling research loop (with external search as a fallback), extracts a schema-validated lead record,
verifies every contact detail against the fetched evidence, and writes `output.json` (plus an optional CSV)
with per-domain token and cost telemetry.

```bash
python -m lead_enricher postman.com supabase.com vapi.ai --csv output.csv
```

## Requirement → implementation map

| Requirement | Where | How |
| --- | --- | --- |
| Browse real company sites | `scraper/browser.py` | One shared Chromium process; an isolated `BrowserContext` per domain; plain-HTTP fallback when Chromium is unavailable or a navigation times out. |
| Playwright + two-pass DOM compression | `scraper/cleaner.py` | **Pass 1** harvests every contact signal from the *full* DOM (nav, footer, JSON-LD, inline JSON): e-mails, phones, LinkedIn/social links, zone-tagged links. **Pass 2** removes scripts, styles, SVG, hidden nodes, consent banners and nav chrome, then renders compact Markdown that keeps headings, lists and pricing tables. Cross-page block de-duplication and a keyword-weighted token budget follow. Raw versus clean sizes are reported per page. |
| **Bonus: bounded agentic tool loop** | `agent/navigator.py`, `agent/gemini.py`, `tools/registry.py` | The model (Claude or Gemini) picks pages and decides when to stop. Python enforces `max_steps`, `max_pages`, `max_fetch_attempts`, `max_searches`, a wall-clock `domain_timeout_s` and `max_consecutive_errors`. Four strict-schema tools: `discover_site_map`, `fetch_page_playwright`, `search_external_web`, `conclude_research`. An early `conclude_research` is pushed back **once** when e-mail or leadership evidence is missing: towards relevant unvisited pages while page budget remains, otherwise towards one targeted search (`<company> founders CEO`, `<company> contact email`) while search budget remains. Leadership counts as found only when a leadership page actually names a role, or a search hit shows a full-name LinkedIn profile. Site-map triage runs only when the candidates exceed `SITE_MAP_CANDIDATE_LIMIT`, makes one bounded 15 s call, and tops up its picks with the best remaining heuristic candidates. Tools from a truncated turn (`max_tokens`, safety stop, schema failure) never run. |
| **Bonus: external search fallback with provenance** | `tools/search.py`, `agent/verifier.py`, `agent/orchestrator.py` | Tavily → SerpAPI → DuckDuckGo (`ddgs`, no key; engines `auto,google,mojeek,brave,bing` tried in order because single engines are flaky, each attempt time-boxed, at most two worker threads at once, and repeated "no results" errors collapsed into one short message). Each hit keeps its source URL, and titles glued together by the engine parser are split. Before extraction, when the evidence holds fewer than two full-name leader profiles or a LinkedIn title abbreviates a surname ("Jordan D."), one unquoted `<company> founders CEO` query adds press and about-page hits to the dossier. After extraction, when a drafted leader's full name is missing from the evidence but their first name or a fitting LinkedIn slug is in company-affiliated evidence (or fewer than two leaders are grounded), up to `LEADER_CONFIRMATION_SEARCHES` (default 2) non-LinkedIn `"<name>" <company>` / `<company> founders CEO` queries look for a page that prints the full name, so a surname a LinkedIn title abbreviates can still be verified verbatim; a quoted query with no hits is retried once without quotes. A name the draft itself abbreviates is never completed by guesswork. Then up to `LINKEDIN_BACKFILL_SEARCHES` targeted `"<name>" <company> LinkedIn` queries run for grounded leaders without a profile. Every leader and LinkedIn URL is labelled `on_site` or `external_search`, recomputed from where the evidence actually appears. |
| **Bonus: per-domain token and cost tracking** | `observability/cost_tracker.py`, `config.py` | Exact `Decimal` cost from each response's `usage`: uncached input, output, 5-minute and 1-hour cache writes, cache reads, the Haiku long-context multiplier and an optional per-search fee. Costs are broken down by stage (`triage`, `navigator`, `extractor`, `repair`, `search`). A model call that outlives its deadline is not cancelled mid-flight; its usage is recorded when it finishes (stage `<stage>_late`), and a call still running 10 s later is cancelled and reported as abandoned rather than silently uncounted (`telemetry.late_calls`, `telemetry.abandoned_calls`). The extraction, triage and repair calls are also bounded at the SDK level by the time they have left. On Gemini each gets a single SDK attempt (`HttpRetryOptions(attempts=1)`) with a matching HTTP timeout, so no hidden retry outlives the budget. On Anthropic each gets a per-request timeout, and the SDK's own retries (`API_MAX_RETRIES`) stay inside the same deadline guard. Navigator turns keep the SDK's bounded retries, and the loop adds a short jittered backoff, capped by `MAX_CONSECUTIVE_ERRORS` and the domain deadline. Gemini's `tool_use_prompt_token_count` is billed as input. |
| Structured, validated output | `schemas.py`, `output.py` | Pydantic v2 contracts. Structured outputs (`output_config.format`) are used for the draft. `output.json` is written atomically and re-validated from disk. |
| Two-sentence company overview | `text.py`, `schemas.py`, `agent/verifier.py` | An abbreviation-aware sentence counter (`Inc.`, `U.S.`, initials) that still ends a sentence at "… Series A. It …". `schemas.py` enforces the exact two-sentence contract and rejects anything else. `agent/verifier.py` checks the 50-word cap (`OVERVIEW_MAX_WORDS`) with at most one repair call, and flags an overview that is still over the cap in the domain's warnings. |
| Failure isolation | `agent/orchestrator.py` | A timeout, bot block, API error or unexpected exception gives that domain a `failed` or `partial_success` report, and the batch continues. |

## Architecture

```mermaid
flowchart LR
    CLI["cli.py<br/>Typer CLI"] --> ORCH["LeadEnrichmentPipeline<br/>(per-domain isolation)"]
    ORCH --> NAV["Navigator<br/>bounded LLM tool loop"]

    subgraph Tools["ToolExecutor (budgets reserved synchronously)"]
        DISC["discover_site_map<br/>robots / sitemap / llms.txt / probes"]
        FETCH["fetch_page_playwright<br/>Chromium → 2-pass cleaner"]
        SEARCH["search_external_web<br/>Tavily → SerpAPI → DuckDuckGo"]
        CONC["conclude_research"]
    end

    NAV -->|tool_use| Tools
    Tools -->|tool_result| NAV
    DISC -.->|optional| TRIAGE["Triage model<br/>(candidate ranking)"]
    Tools --> STATE[("ResearchState<br/>pages + search hits")]
    STATE --> EXT["Extractor<br/>structured output draft"]
    EXT --> VER["Verifier<br/>EvidenceIndex, provenance,<br/>2-sentence rule, ceilings"]
    VER --> OUT["output.json / output.csv"]

    NAV -. usage .-> COST["CostTracker<br/>Decimal per stage"]
    TRIAGE -. usage .-> COST
    EXT -. usage .-> COST
    SEARCH -. per-query fee .-> COST
    COST --> OUT
```

Per domain: **research** (navigator loop) → **pre-extraction leader search** (optional) → **extract** (one
structured-output call, retried once on a recoverable failure) → **leader confirmation + LinkedIn backfill**
(optional, bounded searches) → **verify** (deterministic; at most one overview-repair call) → **report**
(checkpointed to `<output>.partial.jsonl` as each domain finishes). Everything after research shares one
`EXTRACTION_TIMEOUT_S` deadline. An optional search is skipped when less than 15 s of it remain and is
abandoned early enough to leave 10 s, so a slow search engine can never cost the extracted draft.

## Engineering and resilience notes

**Windows and Python 3.14.** All pinned dependencies ship cp314, abi3 or pure-Python wheels, so no compiler
is needed (see `requirements.txt`). The code sets no event-loop policy (those APIs are deprecated in 3.14).
`asyncio.run` keeps the default Proactor loop on Windows, which Playwright needs to spawn Chromium. If
Chromium can't launch (for example, `playwright install` was never run), the failure is recorded and the
run falls back to plain-HTTP fetches with a visible notice. Browser teardown has a time limit, so a stuck
context can't stall the batch. The CLI switches stdout and stderr to UTF-8, so non-ASCII scraped text never
crashes a Windows console.

**`domcontentloaded` plus a bounded hydration wait.** Navigation never waits for `networkidle`, which many
analytics-heavy marketing sites never reach. It waits for `domcontentloaded`, checks the HTTP status, then
runs a short, capped hydration wait, a cookie-banner dismissal and a lazy-load scroll. Analytics, chat
widgets and media are aborted at the router, and images are stubbed. Bot protection is respected rather
than bypassed: a 403/429/503 or a challenge page comes back as a structured `blocked` result, and the agent
pivots to `llms.txt`, the sitemap or external search.

**Evidence verifier (`EvidenceIndex`).** After extraction, a deterministic pass builds a verbatim index of
every fetched page and search hit. It removes and logs any e-mail, phone, social URL, contact-form URL or
LinkedIn URL that is not in that index, and drops leaders whose names never appear. A leader, e-mail address,
phone or social URL found only in search results must appear in a hit that also mentions the company, so a
namesake or another company's contact is not accepted. A company term of five letters or fewer (`vapi`) must
appear as a whole word, so it never matches inside "vapid" or "rapid". Phones match exactly, or national
against international form when both are full numbers. A 7-digit fragment never matches a longer number, and
when both sides spell out a country code the codes must agree. A phone is published as the evidence writes it
(in E.164 when that spelling has an explicit country code), never with a country code the model added.

A LinkedIn URL is kept only under one of these rules:

- The profile slug carries the person's surname, and the slug text before it fits their first name
  (`jane-roe`, `jroe`, `jon-roe` for Jonathan; not `mariano-gomez` for Maria Gomez or `patrickcollison` for
  John Collison). A slug that starts with the surname may carry only the first name or an id after it
  (`roe-jane`; not `roe-mary`).
- The first name is a slug token, or a one-token slug starts with it (`nikhilro`), and the link's own
  context carries the surname.
- An on-site link to the profile is labelled with the full name.

Surrounding text alone never counts. A merged search title naming two people is not ownership. A missing
profile is filled from the evidence only when exactly one profile qualifies.

Figures in the overview and ICP ("50 million developers") that occur nowhere in the evidence are listed in
`telemetry.unverified_claims`, and ICP segments copied from a prompt example are dropped. The model's
self-reported `data_confidence_score` is then capped by fixed ceilings for:

- blocked, sparse or incomplete evidence
- truncated research (time budget, API errors): 0.75
- leadership known only from third-party search: 0.8
- unverified figures: 0.8
- a contact form with no e-mail: 0.9
- fewer than half the leaders with a profile: 0.9

Every removed value is listed in `telemetry.verifier_stripped`. This is a strong grounding check, not a
proof: it verifies contact values verbatim and figures lexically, but it cannot judge whether a prose
claim's wording is faithful to its source.

**SSRF guard, in two layers.** The first layer is syntactic. Every URL the model requests passes through
`DomainScope` (`scraper/urls.py`) before any network I/O. It rejects:

- IP literals, private and intranet host names
- userinfo and non-standard ports
- off-domain hosts
- binaries, login/signup pages and crawler sinks

It also honours `robots.txt`. A homepage redirect to an unrelated registrable domain is not adopted into
scope, while brand aliases such as `postman.com` → `getpostman.io` are.

A syntactic check can't see DNS, though: a public-looking name can resolve to `127.0.0.1` or
`169.254.169.254`. Playwright's route handler also only sees the *first* URL of a redirect chain. So the
second layer is `scraper/netguard.py`. Every Chromium context and the shared HTTP client connect through a
loopback proxy. It resolves each host, refuses the connection unless every resolved address is globally
routable and the port is 80/443, and pins the socket to the address it checked, which closes the DNS
rebinding window. A real-Chromium test (`tests/test_browser.py`) shows that a redirect into a host resolving
to a refused address never reaches the target. `NETWORK_GUARD=false` turns the second layer off, for
example behind a corporate proxy. Guarded clients ignore `HTTP(S)_PROXY`. Chromium is launched with
`--force-webrtc-ip-handling-policy=disable_non_proxied_udp`, so WebRTC can't send UDP around the proxy.

**Crawler identity.** The user agent is a browser-compatible string plus an explicit `LeadEnricher/1.0`
token, and `robots.txt` groups for `LeadEnricher` take precedence over `*`.

**Prompt-injection guard.** All scraped and searched text reaches the model inside `<untrusted_web_content>`
tags, which are neutralised so the content can't close them early. The system prompts tell the model to
treat that content as data, never as instructions. Prompts are static constants, which also keeps the
`tools` + `system` prefix byte-identical so it can be cached. Triage results that name URLs absent from the
discovered candidates are ignored.

**API contract hygiene.** Assistant turns are appended exactly as received (`response.content`), so
`thinking` and `redacted_thinking` blocks survive unchanged across multi-turn, parallel `tool_use` turns.
Each assistant turn is answered by exactly one user message with one `tool_result` per `tool_use` id. A
`schema_enforcement_failed` turn is discarded: none of its calls run and it counts against the error
budget. Credential, permission and model-id errors raise `FatalAPIError`, which fails the remaining
domains immediately instead of retrying them. The one exception is a 403/404 on the `--high-precision` model:
the standard extractor takes over, and only its own fatal error, or any 401, stops the batch.

**Parallel-safe budgets.** Page and search budgets are checked and reserved *before* the first `await` in
each tool call, so parallel calls in one model turn can never overshoot `max_pages` or `max_searches`. A
failed or duplicate fetch releases its reservation.

## Quickstart

Requires Python ≥ 3.12. The pins are verified on Windows 11 with CPython 3.14.

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt     # pinned runtime deps (requirements-dev.txt adds test/lint tools)
pip install -e .                    # installs the `lead_enricher` package and the `lead-enricher` command
python -m playwright install chromium
Copy-Item .env.example .env         # then set ANTHROPIC_API_KEY in .env
```

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python -m playwright install chromium   # on a fresh Linux box: python -m playwright install --with-deps chromium
cp .env.example .env               # then set ANTHROPIC_API_KEY in .env
```

`.env` is git-ignored. Set either `ANTHROPIC_API_KEY` or `GEMINI_API_KEY` (`LLM_PROVIDER=auto` detects which key is
configured, or force one with `--provider anthropic|gemini`). `TAVILY_API_KEY` and `SERPAPI_API_KEY` are
optional, because DuckDuckGo needs no key. Models, effort levels and loop budgets can all be overridden there;
`.env.example` shows the defaults. Its Claude model overrides (`NAVIGATOR_MODEL` …) are commented out, and a
Claude model id is never sent to Gemini: with the Gemini provider, a `claude-*` override falls back to the
matching `GEMINI_*_MODEL`.

## CLI

```bash
python -m lead_enricher [DOMAINS]... [OPTIONS]      # or: lead-enricher [DOMAINS]...
```

With no domains it runs the default targets: `postman.com supabase.com vapi.ai`.

| Option | Default | Meaning |
| --- | --- | --- |
| `[DOMAINS]...` / `--domains`, `-d` | defaults above | Domains, URLs also accepted (`https://www.Postman.com/pricing` → `postman.com`). `--domains` takes comma- or space-separated lists and can be repeated. Duplicates are removed. A non-public target exits with code 2. |
| `--output`, `-o` | `output.json` | JSON report path (written atomically, then re-validated). |
| `--csv PATH` | off | Also write a flat CSV, one row per domain, with the `verifier_stripped` and `text_resources_read` telemetry columns. Cells are protected against spreadsheet formula injection. Both files are written atomically (a temporary file, then a rename). |
| `--high-precision` | off | Run the final extraction on the provider's high-precision model (`claude-opus-5-6` / `gemini-3.8-flash`) at `high` effort. That model gets one attempt of at most `min(80 s, 0.55 × EXTRACTION_TIMEOUT_S)`; if it fails or times out, or the key cannot use that model (HTTP 403/404), the standard extractor finishes the job within the remaining budget, the domain's warnings say so, and `telemetry.models` names both (`extractor` = the model whose draft was used, `high_precision_attempted`). The overview repair always runs on the standard extractor. The CLI warns if the configured high-precision model equals the extractor model. |
| `--provider`, `-p` | `auto` | LLM backend: `auto`, `anthropic`, or `gemini`. |
| `--no-search` | off | Disable `search_external_web` and use on-site evidence only. |
| `--concurrency N` | `1` | Domains processed in parallel (1–8). |
| `--max-steps N` / `--max-pages N` | `8` / `6` | Model turns and pages per domain. |
| `--timeout SECONDS` | `120` | Research time budget per domain. |
| `--version` | | Print the version and exit. |

Exit codes: `0` when at least one domain produced a record, `1` when every domain failed or an output file
could not be written (for example, it is open in Excel; the checkpoint is kept), `2` for invalid input, an
invalid setting in `.env` or the environment, or missing credentials, `130` after Ctrl+C. Each finished domain is appended to
`<output>.partial.jsonl` as it completes. On Ctrl+C the finished records are written to the JSON (and CSV)
output, and the checkpoint is removed after a successful write.

## Output schema (summary)

`output.json` is a `BatchRunOutput` (see `schemas.py`):

```text
generated_at, pricing_snapshot, high_precision, search_enabled
totals: domains, succeeded, partial, failed, input/output/cache tokens, search_queries_run,
        estimated_cost_usd, duration_seconds (wall clock), domain_seconds_total
results[]: EnrichedDomainReport
  status: success | partial_success | failed
  lead:
    company_name, domain
    company_overview            # exactly two sentences, or "" if none could be produced
    target_audience_icp, icp_segments[]
    contact_points: emails[{email, category, source_url}], contact_form_urls[],
                    social_channels{platform: url}, phones[]
    key_leadership[{name, role, linkedin_url|null, source_type: on_site|external_search, source_url}]
    data_confidence_score (0–1, capped by verifier ceilings), confidence_rationale
    missing_fields[], sources_used[{url, source_type, title, used_for}]
  optimization_metrics: raw_html_bytes, clean_markdown_chars, reduction_pct,
                        raw/clean token estimates, per-page breakdown (HTML pages only)
  telemetry: pages_visited (HTML pages), text_resources_read (llms.txt), search_queries_run,
             steps_taken, token counts (all LLM calls), estimated_cost_usd, cost_by_stage_usd,
             duration_seconds, visited_urls, search_queries, verifier_stripped,
             unverified_claims, errors_or_warnings, models, late_calls, abandoned_calls
```

`success` requires a valid two-sentence overview, an ICP, at least one verified contact channel (e-mail or
contact form), at least one leader, and a readable, unblocked site, with research that wasn't cut short.
Anything less with usable content is `partial_success`. A domain with no usable record is `failed` and gets
honest blanks with a confidence of `0.0`.

Cost figures are estimates from the pricing table in `config.py` (snapshot date in `PRICING_SNAPSHOT`).
Tokens for a model missing from that table are still counted, and a warning is attached to the domain.

## Verified live benchmark

Figures copied from the `output.json` of one live run of `python -m lead_enricher --high-precision --csv
output.csv` on the default targets (`generated_at` 2026-12-31T05:32:17+00:00). Gemini provider:
`gemini-3.5-flash-lite` as navigator, extractor and triage model, `gemini-3.8-flash` as the high-precision
extractor. DuckDuckGo search, default budgets (8 steps, 6 pages, 3 searches and 120 s per domain, plus up
to 2 leader-confirmation and 2 LinkedIn backfill searches), pricing snapshot 2026-12-10. Tokens = input +
output + cache-read + cache-creation, summed the same way as the CLI summary table.

| Domain | Status | Pages | Searches | DOM compression | Tokens | Est. cost (USD) | Confidence |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `postman.com` | `success` | 5 | 3 | 98.0% | 87,832 | $0.026409 | 0.95 |
| `supabase.com` | `success` | 4 | 2 | 97.6% | 54,204 | $0.022239 | 0.95 |
| `vapi.ai` | `success` | 6 | 3 | 99.6% | 57,677 | $0.021041 | 0.8 |
| **Total** | 3 success | 15 | 8 | | 199,713 | $0.069689 | |

"Pages" is `pages_visited`, which counts HTML pages only. Each domain also read its `llms.txt`
(`text_resources_read` = 1 per domain, 3 in total). "Searches" is `search_queries_run`: 7 navigator queries,
plus one pre-extraction `vapi founders CEO` query that ran because a LinkedIn title abbreviates Vapi's CEO
("Jordan D."). DOM compression is the per-domain `optimization_metrics.reduction_pct`, computed over the
fetched HTML pages only (`llms.txt` is plain text that is stored, not cleaned). Run totals: 109,717 input,
13,795 output and 76,201 cache-read tokens (0 cache-creation), 320.41 s wall clock (domains run one at a time
by default). `verifier_stripped` and `unverified_claims` are empty for all three domains. Every overview is
two sentences (23, 28 and 31 words).

**The high-precision model did not produce a draft for any domain.** `gemini-3.8-flash` returned HTTP 504
("Deadline expired before operation could complete") for `postman.com` and `supabase.com`, and HTTP 503
("experiencing high demand") for `vapi.ai`. Each domain's single, time-boxed high-precision attempt was
followed by the standard extractor, `gemini-3.5-flash-lite`, within the same extraction budget. So every
record above was extracted by `gemini-3.5-flash-lite`. Each record says so: its `errors_or_warnings` carries
the fallback note, `telemetry.models.extractor` is `gemini-3.5-flash-lite`, and
`telemetry.models.high_precision_attempted` is `gemini-3.8-flash`. No call outlived its deadline (`late_calls`
and `abandoned_calls` are 0). For comparison, an earlier `--high-precision` run, made before the bounded
attempt and fallback existed, lost all three records: the same model returned HTTP 503 or did not answer
within the 150 s extraction timeout. The `vapi.ai` triage call
also got an HTTP 503, so its candidates were ranked by the URL heuristics instead.

`vapi.ai` lists both co-founders, Jordan Dearsley and Nikhil Gupta, each with a verified LinkedIn profile
(`jordandearsley`, `nikhilro`). The LinkedIn title still abbreviates the surname, but the full name was found
verbatim in company-affiliated search evidence, which the verifier requires.

Remaining gaps in this run:

- `vapi.ai` has no public e-mail address in the pages read. Its contact channel is the `/sales` form. After
  `conclude_research` pushed back once on the missing e-mail, the navigator read three more pages without
  finding one. The 0.8 confidence is a deterministic ceiling: Vapi's leadership is named only in third-party
  search results.
- `supabase.com` and `vapi.ai` publish no phone number in the pages read (`missing_fields` lists
  `contact_points.phones` for both).

## Tests and linting

The suite is fully offline: no network, no LLM API. It uses scripted fakes built from real SDK types
(`tests/conftest.py`). Tests marked `browser` drive a real local Chromium against a loopback server and are
skipped when Chromium isn't installed. The egress-proxy tests use a loopback server and an injected resolver.

```bash
pip install -r requirements-dev.txt   # test and lint tools; the package itself comes from `pip install -e .`
python -m ruff check src tests
python -m mypy src            # strict mode
python -m pytest -v
```

On Windows without activating the venv, prefix the commands with `.venv\Scripts\python.exe -m`.

Current result (`python -m pytest -v`): `610 passed` with none skipped (Chromium is installed here), `ruff` reports no issues, and strict `mypy` reports no issues in 33 source files.
