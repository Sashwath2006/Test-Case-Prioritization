# Product plan

How the thesis code becomes an open-source tool that other people use. Written Tue 8 Dec 2026. Nothing here starts before the thesis is submitted (Sun 27 Dec 2026), except keeping the code in the layers described in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Pitch

**One line:** open-source test prioritization for any repo. Failures in seconds, not minutes. No servers, no lock-in.

**What it does:** before a CI run, it ranks the test files so the ones most likely to catch this change's bug run first, cheapest first. It works from the first run using only git history, gets better as it reads the CI's test reports, explains every rank, and reports the time, money and CO₂ it saved.

**Who it is for, first:** maintainers of open-source and small-team repositories on GitHub with test suites that take minutes or more.

## Where it fits

Predictive test selection is proven at scale: Facebook's system, learned from past changes and test outcomes, roughly halved the cost of testing changes while still reporting over 95% of individual test failures ([Machalica et al. 2019](https://arxiv.org/abs/1810.05286)), and Microsoft published a language-agnostic statistical model for the same job ([Data-driven test selection at scale](https://www.microsoft.com/en-us/research/?p=771328)).

What exists today (checked 8 Dec 2026):

| Tool | Model | Limits |
| --- | --- | --- |
| [CloudBees Smart Tests](https://www.cloudbees.com/blog/how-cloudbees-smart-tests-works) (formerly Launchable) | commercial SaaS, LLM-based similarity | paid; code data goes to a service |
| [Develocity Predictive Test Selection](https://docs.gradle.com/develocity/2026.2/administration/build-acceleration/predictive-test-selection/) | commercial | Gradle and Maven builds only |
| [Datadog Test Impact Analysis](https://docs.datadoghq.com/tests/test_impact_analysis/setup/javascript/) | commercial, code coverage | per-language setup; requires Datadog |
| [pytest-testmon](https://pypi.org/project/pytest-testmon) | open source (MIT), coverage | Python only |
| [Skippy](https://github.com/skippy-io/skippy) | open source (Apache 2) | Java/JVM only |
| [PruneTest](https://github.com/cjlee1/PruneTest) | open source (MIT), ML, GitHub Action | dashboard needs hosted Postgres and ClickHouse. Closest rival: study it. |

**The gap this tool fills:** open source, any language, no external services, cost-aware (minutes, money, CO₂), explains every decision, and benchmarked on a published dataset (RTPTorrent, with APFD against baselines).

## Product principles

1. Works on day 0 with only git (co-change and BM25 relevance).
2. Safe by default: modes move from `order` (never skips) to `failfast` to `select`.
3. Fail-open: if the tool fails, the full suite runs.
4. No servers; no data leaves the repository.
5. Every rank comes with a one-line reason.
6. Every run reports what it saved.
7. Learns as CI runs: P and C switch on as test reports accumulate.

## How it is delivered

| Form | When | Notes |
| --- | --- | --- |
| CLI + Python library | v0.1 | The base everything else wraps. Installable with `pipx` or `uvx`. `rank --format json` is the stable API for other languages. |
| GitHub Action | v0.1 | Main adoption channel. Restores the store from the CI cache, ranks, runs, learns, posts a job summary. |
| Generic runner mode | v0.1 | `tool rank --format paths \| xargs <runner>` works with any runner that takes file paths. |
| pytest plugin | v0.1 | Reorders collected tests with `pytest_collection_modifyitems`. |
| Jest sequencer, JUnit 5 `ClassOrderer` | v0.2 | Thin adapters over the CLI. |
| MCP server / agent tool | v0.2 | Lets coding agents run the riskiest tests first after each edit. |
| VS Code extension, GitLab template | v0.3 | |
| Hosted or self-hosted dashboard | later, only with real users | Possible paid tier (open core). The core stays free. |

**Not SaaS.** Large vendors already sell it; sending code diffs to a service triggers security reviews; and servers, uptime and billing are too much for a solo maintainer. "Nothing leaves your repository" is the selling point.

If JavaScript or Java users grow, consider shipping a standalone binary so they do not need a Python runtime.

## Roadmap

**Thesis (now to 27 Dec):** build per `PLAN.md` inside the agreed layers. No product work.

**v0.1 (January–February 2027, about 5 weekends):**
- Rename the project (check PyPI, npm and GitHub first).
- JUnit XML reader with per-framework test-identity mappers.
- SQLite store, cached in CI, rebuilt from git if lost.
- CLI: `init`, `learn`, `rank`, `simulate`, `report`, `doctor`.
- Policies `order` and `failfast`; guardrails; fail-open.
- GitHub Action with a job summary (time saved, first failure time, money and CO₂ with configurable rates).
- pytest plugin and generic runner mode.
- Docs site (MkDocs) and three example repos (Python, JavaScript, Java).

**v0.2:** Jest sequencer, JUnit 5 orderer, flaky-test detection and down-weighting, MCP/agent tool.

**v0.3:** `select` with a miss-rate budget tuned by adaptive conformal inference, exploration for skipped tests, GitLab template, VS Code extension.

## Launch plan

**Proof before launch:**
- The thesis benchmark table (APFD and APFDc against baselines on RTPTorrent) goes in the README.
- Run `simulate` and then `order` mode on 3–5 popular open-source repositories (in forks, on GitHub Actions) and publish the results as case studies.
- Offer maintainers a pull request that adds the Action in `order` mode, which never skips a test. (pytest-testmon uses the same tactic: it offers to set itself up in open-source projects with nothing deselected at first.)

**Repository hygiene:** Apache-2.0 licence; CONTRIBUTING and CODE_OF_CONDUCT; issue templates; CI badge; semantic versioning; PyPI trusted publishing; "add a runner adapter for X" as good first issues.

**Channels:** Show HN; r/Python, r/devops, r/programming; a dev.to article on the RTPTorrent results; LinkedIn; PyCon India and local meetups; an arXiv preprint of the thesis.

**Success measures:** Action installs, outside pull requests and issues filed, not stars.

## Risks

- **Flaky tests** distort P. Detect tests that flip without a related change and down-weight them (Facebook retried failed tests aggressively when collecting training data for the same reason).
- **Order-dependent tests** can break when reordered. Offer groups that keep their order, and a warning mode.
- **CI is stateless.** Keep the store in the CI cache and rebuild from git when it is missing.
- **Trust.** People fear skipped tests. Hence `order` by default, `simulate` before `select`, and a savings report on every run.
- **Maintenance load.** Keep the core small, push language support into thin adapters, and let contributors own adapters.
