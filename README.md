<div align="center">

# Football-Analytics

<p><strong>Explore StatsBomb Open Data matches, train a baseline xG model, and export dark-mode shot maps offline.</strong></p>

[![CI](https://img.shields.io/github/actions/workflow/status/lilbordyyy/Football-Analytics/ci.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=E6EDF3&labelColor=0D1117)](https://github.com/lilbordyyy/Football-Analytics/actions/workflows/ci.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/lilbordyyy/Football-Analytics/github-code-scanning/codeql?style=flat-square&label=CodeQL&logo=github&logoColor=E6EDF3&labelColor=0D1117)](https://github.com/lilbordyyy/Football-Analytics/actions/workflows/github-code-scanning/codeql)
[![Release](https://img.shields.io/github/v/release/lilbordyyy/Football-Analytics?style=flat-square&label=Release&logo=github&logoColor=E6EDF3&labelColor=0D1117&color=1F6FEB)](https://github.com/lilbordyyy/Football-Analytics/releases)
[![Platform](https://img.shields.io/badge/Platform-Python%203.11%2B-8957E5?style=flat-square&logo=python&logoColor=E6EDF3&labelColor=0D1117)](#quick-start)
[![Offline](https://img.shields.io/badge/Offline-100%25-238636?style=flat-square&labelColor=0D1117)](#faq)
[![License](https://img.shields.io/badge/License-MIT-30363D?style=flat-square&labelColor=0D1117)](LICENSE)

<p><a href="#quick-start">Quick Start</a> · <a href="#faq">FAQ</a> · <a href="#guides">Guides</a> · <a href="#license">License</a></p>

<img src="docs/hero-preview.svg" width="860" alt="Football-Analytics offline pipeline and CLI preview">

</div>

## Highlights

- **Cached StatsBomb Loader & Parallel Batching:** Downloads competitions, matches, and events JSON once using Python's stdlib `urllib` + `ThreadPoolExecutor` (`fma fetch-competition`), saves atomically to `data/raw/`, and maintains a local SQLite metadata index (`fma search`).
- **Shot, Pass & Carry Extraction:** Computes exact goal distance, visible goal angle, completion rates, progressive actions, and 12×8 Markov Expected Threat (`xT`) added via `fma xt`.
- **xG Models & Calibration:** Extracts optional `shot.freeze_frame` spatial features, trains Logistic Regression or `HistGradientBoostingClassifier` pipelines (`--model logreg|hgb|both`), and exports dark-mode calibration curves vs StatsBomb xG.
- **Dark-Mode Shot Maps:** Renders attacking-half shot maps sized by xG and colored by outcome (goals vs non-goals) directly to PNG without a GUI backend.
- **Match Visualizations & HTML Dossiers:** Exports per-team cumulative xG timelines (`fma xg-timeline`), completed-pass networks (`fma pass-network`), and portable dark-mode HTML Match Dossiers with base64-embedded charts (`fma report`).
- **Player Similarity Finder:** Builds standardized per-90 player vectors across cached matches or a fixture and ranks cosine-similar players (`fma similar`).
- **CLI & Notebook Ready:** Ships the `fma` command-line tool, a starter EDA notebook, and 100% offline `pytest` fixtures.

## Quick Start

Install dependencies with [uv](https://docs.astral.sh/uv/):

```powershell
git clone https://github.com/lilbordyyy/Football-Analytics.git
cd Football-Analytics
uv sync --extra dev
uv run fma analyze tests/fixtures/sample_match_events.json
uv run fma train-xg tests/fixtures/sample_match_events.json --model both --calibration-out outputs/calibration.png
uv run fma shot-map tests/fixtures/sample_match_events.json --team "Home FC" --out outputs/home_shots.png
uv run fma xg-timeline tests/fixtures/sample_match_events.json --out outputs/xg_timeline.png
uv run fma pass-network tests/fixtures/sample_match_events.json --team "Home FC" --out outputs/home_passes.png
uv run fma xt tests/fixtures/sample_match_events.json --top 5
uv run fma report tests/fixtures/sample_match_events.json --out outputs/match_dossier.html
uv run fma similar "Player 1-1" tests/fixtures/sample_match_events.json --top 5
```

Fetch a real StatsBomb Open Data match or full tournament into the local cache (`data/raw/`) and search cached matches offline:

```powershell
uv run fma fetch --match-id 3869685
uv run fma fetch-competition --competition-id 43 --season-id 106 --max-workers 4
uv run fma search "Argentina"
uv run fma analyze data/raw/events/3869685.json
```

## Guides

<a id="faq"></a>
<details>
<summary><strong>FAQ</strong></summary>

**Where does the data come from?**
It reads the public [StatsBomb Open Data](https://github.com/statsbomb/open-data) repository on GitHub. Nothing is scraped.

**Do I need internet access after fetching a match?**
No. All fetched JSON files stay in `data/raw/` (gitignored), and the test suite runs offline using the built-in fixture.

**How do I run the starter notebook?**
Run `uv sync --extra dev --extra notebooks`, then `uv run jupyter notebook notebooks/01_match_eda.ipynb`.

**How do I run checks?**
Run `uv run ruff check .` and `uv run pytest -v`.

</details>

---

<div align="center">

<a id="license"></a>
**Built by [lilbordyyy](https://github.com/lilbordyyy)** · [MIT License](LICENSE)

<sub>Built and tested with help from Google Antigravity.</sub>

</div>
