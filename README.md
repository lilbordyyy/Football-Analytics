<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/hero-light.svg">
  <img src="docs/hero-dark.svg" width="880" alt="Football-Analytics offline pipeline and CLI preview">
</picture>

<p>
  <a href="https://github.com/lilbordyyy/Football-Analytics/releases"><img src="https://img.shields.io/github/v/release/lilbordyyy/Football-Analytics?style=flat&amp;label=Release&amp;labelColor=0D1117&amp;color=F5C451" alt="Latest release"></a>
  <a href="https://github.com/lilbordyyy/Football-Analytics/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/lilbordyyy/Football-Analytics/ci.yml?branch=main&amp;style=flat&amp;label=CI&amp;labelColor=0D1117&amp;color=30D158" alt="CI status"></a>
  <a href="https://github.com/lilbordyyy/Football-Analytics/security/code-scanning"><img src="https://github.com/lilbordyyy/Football-Analytics/actions/workflows/github-code-scanning/codeql/badge.svg" alt="CodeQL status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-FF453A?style=flat&amp;labelColor=0D1117" alt="License: MIT"></a>
</p>

<p><a href="#quick-start">Quick Start</a> · <a href="#highlights">Highlights</a> · <a href="#faq">FAQ</a> · <a href="https://github.com/lilbordyyy/Football-Analytics/releases">Releases</a></p>

</div>

Turn public StatsBomb Open Data matches into xG models, Expected Threat grids, dark-mode shot maps, and offline HTML dossiers right on your machine.


## Highlights

Think of `fma` as a match-day lab in your terminal: download a match or tournament once, then train models, plot pitch charts, and compare players completely offline.

| Command | Mode | Purpose |
| :--- | :--- | :--- |
| `fma fetch` / `fma fetch-competition` | ![Online once](https://img.shields.io/badge/Online%20once-409CFF?style=flat&labelColor=0D1117) | Download one match or a full tournament into `data/raw/` via stdlib `urllib` and `ThreadPoolExecutor` |
| `fma search` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Search your local SQLite cache by team, competition, or season (`--refresh` updates `competitions.json`) |
| `fma analyze` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Print per-team shots, goals, StatsBomb xG, pass accuracy, and progressive passes |
| `fma train-xg` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Train `logreg`, `hgb` (`HistGradientBoostingClassifier`), or `both` with optional calibration curves |
| `fma xt` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Score a 12×8 Markov Expected Threat (`xT`) grid across completed passes and carries |
| `fma shot-map` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Render dark-mode attacking-half shot maps sized by xG and colored by outcome |
| `fma xg-timeline` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Export cumulative per-team xG timelines across match minutes |
| `fma pass-network` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Plot a team's completed-pass network (`--min-passes` threshold supported) |
| `fma report` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Build a portable dark-mode HTML Match Dossier with base64-embedded PNG charts |
| `fma similar` | ![Offline](https://img.shields.io/badge/Offline-30D158?style=flat&labelColor=0D1117) | Rank cosine-similar players from standardized per-90 feature vectors |

> [!TIP]
> Want to try every model and chart before downloading anything? Run `fma` against the built-in sample match at `tests/fixtures/sample_match_events.json` first.

## Quick Start

### Windows Installer (Recommended)

1. Download `Football-Analytics-vX.Y.Z-Setup.exe` from [GitHub Releases](https://github.com/lilbordyyy/Football-Analytics/releases) (or the `football-analytics-windows-installer` artifact from [GitHub Actions](https://github.com/lilbordyyy/Football-Analytics/actions/workflows/ci.yml)).
2. Run the installer. It installs per-user into `%LOCALAPPDATA%\Programs\Football-Analytics` with no admin rights required. If Windows SmartScreen appears on an unsigned build, click **More info** -> **Run anyway**.
3. Open **Football-Analytics Terminal** from the Start Menu. First launch sets up the `uv` environment automatically, then you can run `fma` commands directly.

### CLI / Source Setup

1. Clone the repository and install dependencies with [uv](https://docs.astral.sh/uv/) (Python 3.11+ required):

```powershell
git clone https://github.com/lilbordyyy/Football-Analytics.git
cd Football-Analytics
uv sync --extra dev
```

2. Run the pipeline offline on the bundled sample match:

```powershell
uv run fma analyze tests/fixtures/sample_match_events.json
uv run fma train-xg tests/fixtures/sample_match_events.json --model both --calibration-out outputs/calibration.png
uv run fma shot-map tests/fixtures/sample_match_events.json --team "Home FC" --out outputs/home_shots.png
uv run fma xg-timeline tests/fixtures/sample_match_events.json --out outputs/xg_timeline.png
uv run fma pass-network tests/fixtures/sample_match_events.json --team "Home FC" --out outputs/home_passes.png
uv run fma xt tests/fixtures/sample_match_events.json --top 5
uv run fma report tests/fixtures/sample_match_events.json --out outputs/match_dossier.html
uv run fma similar "Player 1-1" tests/fixtures/sample_match_events.json --top 5
```

3. Fetch a real StatsBomb Open Data match or tournament once, then search and analyze it offline:

```powershell
uv run fma fetch --match-id 3869685
uv run fma fetch-competition --competition-id 43 --season-id 106 --max-workers 4
uv run fma search "Argentina"
uv run fma analyze data/raw/events/3869685.json
```

> [!NOTE]
> Everything in step 2 works offline out of the box. Step 3 caches downloaded JSON files and your SQLite search index in `data/raw/` (gitignored), so repeat runs need no internet.

### Custom shot-map fixture (offline)

After setup, save this small, fictional StatsBomb-style event array as `custom_events.json`:

```json
[
  {
    "type": {"name": "Shot"}, "period": 1, "location": [108, 40],
    "team": {"name": "Home FC"}, "player": {"name": "Player A"},
    "shot": {"outcome": {"name": "Goal"}, "statsbomb_xg": 0.5}
  },
  {
    "type": {"name": "Shot"}, "period": 1, "location": [85, 23],
    "team": {"name": "Away FC"}, "player": {"name": "Player B"},
    "shot": {"outcome": {"name": "Saved"}, "statsbomb_xg": 0.2}
  }
]
```

Export just the Home FC shots to a PNG:

```powershell
uv run fma shot-map custom_events.json --team "Home FC" --out outputs/custom_shots.png
```

Open `outputs/custom_shots.png` to see the one selected shot. Remove the `--team`
filter to plot both teams, or save a smaller event array to test another subset.
No `fma fetch` or network access is needed.

## Guides

<a id="faq"></a>
<details>
<summary><strong>FAQ</strong></summary>

**Where does the match data come from?**<br>
It reads the public [StatsBomb Open Data](https://github.com/statsbomb/open-data) repository on GitHub. Nothing is scraped.

---

**Do I need internet access after fetching a match?**<br>
**No.** Downloaded JSON files and your SQLite search index stay in `data/raw/` (gitignored), and the entire test suite runs offline using the built-in fixture.

---

**What can I build with `fma`?**<br>
- Match summaries, expected goals (`xG`) models, and reliability calibration plots.
- 12×8 Markov Expected Threat (`xT`) rankings and per-90 player similarity searches.
- Dark-mode PNG pitch charts and portable HTML Match Dossiers.

---

**How do I open the starter notebook?**<br>
Run `uv sync --extra dev --extra notebooks`, then open it with `uv run jupyter notebook notebooks/01_match_eda.ipynb`.

---

**How do I run the linter and tests?**<br>
Run `uv run ruff check .` and `uv run pytest -v`. Both run offline against `tests/fixtures/sample_match_events.json`.

---

**How do I uninstall it?**<br>
Open Windows **Installed apps** (or **Add or remove programs**) and uninstall **Football-Analytics**. Your `data/` and `outputs/` folders stay untouched unless you remove them yourself.

</details>

<details>
<summary><strong>Sample Output &amp; Tests</strong></summary>

Verified offline output on `tests/fixtures/sample_match_events.json`:

```text
> uv run fma analyze tests/fixtures/sample_match_events.json
   team  shots  goals  statsbomb_xg  passes  pass_accuracy  progressive_passes
Away FC     18      6          3.32      15            0.8                   4
Home FC     18      6          3.32      15            0.8                   4

> uv run fma train-xg tests/fixtures/sample_match_events.json --model both
xG logreg   | train=27 test=9 | brier=0.0916 log_loss=0.2646 roc_auc=1.0
xG hgb      | train=27 test=9 | brier=0.0015 log_loss=0.0147 roc_auc=1.0

> uv run ruff check .
All checks passed!

> uv run pytest -v
118 passed in 7.66s
```

</details>

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](https://github.com/lilbordyyy/.github/blob/main/CONTRIBUTING.md) and browse [open good first issues](https://github.com/lilbordyyy/Football-Analytics/issues?q=is%3Aopen+label%3A%22good+first+issue%22):

- **Add an offline custom fixture shot-map example** ([#41](https://github.com/lilbordyyy/Football-Analytics/issues/41)) — `good first issue`
- **Multi-match xG benchmarks** — test logistic regression and HGB models on a public StatsBomb competition
- **New pitch visuals & reports** — extend shot maps, pass networks, or the HTML match dossier
- **Offline tests & docs** — add edge-case event parsing tests using `tests/fixtures/`

---

<div align="center">

<a id="license"></a>
**Built by [lilbordyyy](https://github.com/lilbordyyy)** · [MIT License](LICENSE)

<sub>Built and tested with help from Google Antigravity.</sub>

</div>
