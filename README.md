<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/hero-light.svg">
  <img src="docs/hero-dark.svg" width="880" alt="Football-Analytics offline pipeline and CLI preview">
</picture>

<p><a href="#quick-start">Quick Start</a> · <a href="#spec">Commands</a> · <a href="#faq">FAQ</a> · <a href="#license">License</a></p>

</div>

Explore StatsBomb Open Data matches, train xG and xT models, and export dark-mode shot maps and portable HTML dossiers completely offline after caching.

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/bento-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/bento-light.svg">
  <img src="docs/bento-dark.svg" width="880" alt="Football-Analytics module overview">
</picture>

</div>

## Spec

| Command | Purpose |
| :--- | :--- |
| `fma fetch` / `fma fetch-competition` | Download matches or tournaments once via stdlib `urllib` + `ThreadPoolExecutor` into `data/raw/` |
| `fma search` | Query the local SQLite metadata index offline |
| `fma analyze` | Extract shots, goal distance/angle, progressive actions, and summary stats |
| `fma train-xg` | Train Logistic Regression or `HistGradientBoostingClassifier` (`--model logreg|hgb|both`) with calibration plots |
| `fma xt` | Compute 12x8 Markov Expected Threat (`xT`) added per action/player |
| `fma shot-map` | Render attacking-half PNG shot maps sized by xG and colored by outcome |
| `fma xg-timeline` | Export per-team cumulative xG timelines |
| `fma pass-network` | Export completed-pass network visualizations |
| `fma report` | Build a portable dark-mode HTML Match Dossier with base64-embedded charts |
| `fma similar` | Rank cosine-similar players using standardized per-90 vectors |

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

Fetch a real StatsBomb Open Data match or full tournament into `data/raw/` and query it offline:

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
