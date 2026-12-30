# Agent Instructions (Football-Match-Analytics)

- Use short-lived branches and Pull Requests (`Issue -> branch -> PR -> squash-merge -> main`). Never force-push to `main`.
- Issue & PR standard: capitalized prefix (`Feat:`, `Fix:`, `Perf:`, `Docs:`, `Chore:`, `Test:`, `Refactor:`, `Security:`, max ~60 chars), max 2 labels, short bodies (Issues: **Problem/Goal/Done when**; PRs: `Closes #N` + **What & why** + **Verification**).
- Keep changes small, tested, and verified by CI before merging.
- Track `python` conventions:
  - Python: `uv run ruff check .` and `uv run pytest -v`
  - PowerShell: Windows PowerShell 5.1+ compatibility
- Privacy: Never commit real names, local paths, personal emails, private data, or secrets.
- Community defaults (`CONTRIBUTING.md`, `SECURITY.md`, Issue/PR templates, `CODEOWNERS`) are inherited from `lilbordyyy/.github`.

## Day Shift Mode
- **Scope:** This repository only; never read, search, or edit external vaults (`Antigravity-Brain`, `Personal`, `Study`) or unrelated repositories.
- **No Copilot Delegation (`no copilot`):** Execute all auditing, coding, debugging, and testing directly inside Antigravity. Never invoke `copilot.cmd` or assign `@copilot`.
- **Scout Mode (`/day-scout`):** Read-only audit plus prior-art check (`gh search repos` and `search_web`). Open at most 3 issues per repo using the Issue Polish Standard (capitalized prefix, max 2 labels: `<type>` + `proposal`, short **Problem:** / **Goal:** / **Done when:** / **Scope/Constraints:** body). Zero code edits and zero PRs.
- **Builder Mode (`/day-build`):** Stop if an open non-bot PR already exists. Otherwise execute 1 open `day-shift` issue as 1 short-lived branch and 1 Draft PR (`Closes #N`), run all local tests, linters, and Privacy Gate checks, allow at most 2 fix retries per issue, include exact **Verification:** output in the PR body, and never merge or push directly to `main`.
