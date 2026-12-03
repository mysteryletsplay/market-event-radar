# market-event-radar

[![CI](https://github.com/mysteryletsplay/market-event-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/mysteryletsplay/market-event-radar/actions/workflows/ci.yml)

A personal market dashboard and Telegram bot that links macro events (Fed, ECB, US jobs
report, US CPI, euro-area inflation) with market context: volatility, historical event
reactions, Elliott/Fibonacci readings, multi-year highs and lows, and confluence zones for
indices, EUR/USD and crypto.

> **Not financial advice.** This tool is for personal information only. It **never places
> orders** and has no broker connection. All scenarios, probabilities, wave counts and zones
> are estimates and can be wrong. Decisions and risk are entirely yours.

The user interface (dashboard and Telegram messages) is in German; code and docs are in
English. A short German manual is in [docs/ANLEITUNG_DE.md](docs/ANLEITUNG_DE.md).

![Dashboard overview](docs/img/dashboard-overview.png)

![Crypto zones view](docs/img/crypto-zones.png)

*Screenshots show real market data from December 2026. Any scenarios in screenshots are demo
data.*

## What it does

- **Event calendar** from two sources: the Forex Factory weekly feed and a manual
  `events.yaml` (manual entries win). Each source reports its own status; if one fails the
  other keeps working.
- **Market context**: VIX and the implied daily move (VIX/16 rule of thumb), ATR per
  instrument, and a backtest of how each instrument moved on past event days compared with
  normal days.
- **Elliott/Fibonacci module**: ZigZag pivots on real prices, rule-checked impulse and
  A-B-C counts on the weekly and daily chart, up to three alternative counts with targets,
  invalidation levels and Fibonacci time windows.
- **Zone engine**: Fibonacci levels, historical highs/lows (all-time, yearly, cycle, role
  reversals, 200-day/200-week averages) and round numbers are clustered into zones with a
  confluence score. Crypto gets buy zones, target zones, an invalidation and a confirmation
  level; indices, ETFs and FX get a long/short/wait reading.
- **AI scenarios** (optional): the Claude API turns the event, market context and history
  into 2-4 scenarios with probabilities. Each probability is labelled as *market* (taken
  from market pricing found through web search) or *estimate*. Answers are schema-validated,
  cached per event and day, and capped by a daily cost limit.
- **Static dashboard**: one self-contained `site/index.html` (light and dark theme, charts
  with zones and wave labels, every chart backed by a table).
- **Telegram bot**: reminder 60 minutes before an important event, follow-up 90 minutes
  after it, morning brief at 07:30, zone alerts, and a few commands.

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        Y[Yahoo Finance<br/>prices]
        FF[Forex Factory<br/>weekly calendar]
        EV[events.yaml<br/>manual events]
    end
    subgraph Core["market_radar"]
        D[data<br/>prices · calendar]
        DB[(SQLite<br/>data/radar.db)]
        A[analysis<br/>zigzag · elliott · levels<br/>zones · volatility · backtest]
        AI[ai<br/>scenarios · outcome]
        R[dashboard<br/>Jinja2 renderer]
        N[notify<br/>service · scheduler]
    end
    C[Claude API]
    T[Telegram chat]
    H[site/index.html]

    Y --> D
    FF --> D
    EV --> D
    D --> DB
    DB --> A --> DB
    DB --> AI --> DB
    AI <--> C
    DB --> R --> H
    DB --> N <--> T
    N -. schedules .-> D
```

Everything goes through the SQLite store, so each step can be run on its own from the CLI.
`radar serve` runs all of it on a schedule (APScheduler, Europe/Berlin) in one process.

## Setup

Requirements: Python 3.11 or newer.

```bash
git clone https://github.com/mysteryletsplay/market-event-radar.git
cd market-event-radar
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Fill in `.env` (it is git-ignored; never commit it):

| Variable | Needed for | How to get it |
|---|---|---|
| `ANTHROPIC_API_KEY` | AI scenarios (optional) | Claude Console → API keys |
| `TELEGRAM_BOT_TOKEN` | Telegram bot (optional) | Create a bot with [@BotFather](https://t.me/BotFather) |
| `TELEGRAM_CHAT_ID` | Telegram bot (optional) | Send your bot a message, then open `https://api.telegram.org/bot<token>/getUpdates` and read `message.chat.id` |

Without keys the tool still works: prices, calendar, zones, backtest and dashboard need no
account. The bot only answers the one configured chat.

First run:

```bash
radar status          # shows the config and which secrets are set (never their values)
radar update          # fetch prices and events, compute zones, create AI scenarios
radar dashboard       # write site/index.html - open it in a browser
radar notify-test     # send a Telegram test message
radar serve           # scheduler + bot, runs until stopped
```

## Commands

| Command | What it does |
|---|---|
| `radar update [--no-ai]` | Fetch prices and events, recompute zones, generate AI scenarios |
| `radar dashboard [--refresh]` | Render `site/index.html` |
| `radar zones SYMBOL [--intraday] [--refresh]` | Print the zone report, e.g. `radar zones BTC` |
| `radar backtest --event KIND [--force]` | Event-day reaction; kinds: `fomc`, `ecb`, `nfp`, `us_cpi`, `ez_cpi` |
| `radar notify-test` | Send a Telegram test message |
| `radar serve` | Run the scheduler and the bot |
| `radar health [--max-age 300]` | Exit code 0 if `radar serve` wrote a heartbeat recently |
| `radar status` / `radar version` | Configuration overview / version |

Every command takes `--config PATH` (or the `RADAR_CONFIG` variable); log level via
`RADAR_LOG_LEVEL`.

### Telegram

| Message | When |
|---|---|
| Reminder | 60 min before an important event: expectation, scenarios, VIX |
| Follow-up | 90 min after: actual vs. expectation, price before → after, classification |
| Morning brief | Daily 07:30: today's events, VIX, instruments close to a zone |
| Zone alert | Zone reached, zone confirmed (daily close back above it), invalidation broken — at most once per zone and day |

Commands: `/heute`, `/woche`, `/vix`, `/status`, `/zonen`, `/zonen BTC`.

The calendar feed carries no released values. The follow-up therefore shows the actual value
only if the AI found it through web search or you entered it; it is never invented.

## Configuration reference (`config.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `timezone` | `Europe/Berlin` | Zone for all displayed times and schedules |
| `database`, `site_dir`, `events_file` | `data/radar.db`, `site`, `events.yaml` | Paths relative to the config file |
| `base_currency` | `EUR` | Main currency in the crypto views (`EUR` or `USD`) |
| `defaults.<kind>` | see file | Per kind (`index`, `etf`, `fx`, `vol`, `crypto`): `zigzag_daily_pct`, `zigzag_weekly_pct`, `zone_tolerance_pct`, `history` |
| `instruments[]` | 16 instruments | `symbol` (Yahoo), `name`, `kind`, optional `region` (`eu`/`us`), `source_symbol` + `divide_by` for synthetic pairs, plus any default override |
| `vix_symbol`, `fx_symbol`, `btc_symbol` | `^VIX`, `EURUSD=X`, `BTC-EUR` | Reference series |
| `positions` | `{}` | Optional holdings in units; shows the position value at each zone |
| `manual_zones[]` | `[]` | Your own zones: `symbol`, `low`, `high`, `side`, `note` |
| `calendar.currencies`, `calendar.impacts` | `[USD, EUR]`, `[High]` | Filter for the Forex Factory feed (known event kinds are always kept) |
| `backtest.lookback_years` | `2` | History used for event reactions |
| `ai.enabled` | `true` | Switch AI scenarios off entirely |
| `ai.model` | `claude-opus-5-5` | Claude model |
| `ai.use_web_search`, `ai.web_search_max_uses` | `true`, `4` | Let the model look up market pricing |
| `ai.refusal_fallback` | `true` | Let the API re-run a declined request on a fallback model |
| `ai.daily_cost_limit_usd` | `1.00` | Hard stop for AI calls per day (estimated from token usage) |
| `ai.price_*` | `4.0` / `20.0` / `0.01` | Prices used for the cost estimate — adjust if pricing changes |
| `ai.probability_tolerance` | `3` | Scenario probabilities must sum to 100 ± this |
| `notify.reminder_minutes_before` | `60` | Reminder lead time |
| `notify.followup_minutes_after` | `90` | Follow-up delay |
| `notify.morning_brief` | `07:30` | Time of the daily brief |
| `notify.zone_alerts`, `notify.zone_check_minutes` | `true`, `15` | Zone alerts and how often prices are checked |
| `notify.near_zone_pct` | `3.0` | "Close to a zone" threshold in the morning brief |
| `schedule.update_minutes`, `schedule.daily_recalc` | `30`, `23:30` | Refresh interval and nightly recalculation |

`events.yaml` holds manual events (date, local time, kind, title, forecast, notes).
`event_history.yaml` holds past event dates for the backtest. **Both ship with best-effort
values — verify dates and expectations against the official calendars before relying on
them.**

## Running it permanently

**Docker**

```bash
cp .env.example .env    # fill in
docker compose up -d --build
docker compose logs -f radar
```

The container runs as UID 1000 and writes to `./data` and `./site`; make sure that user may
write there. The image has a health check based on `radar health`.

**systemd**: see [deploy/market-event-radar.service](deploy/market-event-radar.service).

The dashboard is a static file. If you serve it, keep it on your local network or put
authentication in front of it.

## Security notes

- Secrets are read only from the environment / `.env`. Logs mask tokens.
- All network calls have timeouts and retries with backoff.
- The bot ignores every chat except `TELEGRAM_CHAT_ID`.
- There is no code path that sends orders anywhere.

## Development

```bash
ruff check . && ruff format --check .
pytest
```

Tests use stored sample data and never touch the network (a socket guard enforces it).
GitHub Actions runs lint and tests on every push.

## Limitations

- Yahoo Finance and the Forex Factory feed are unofficial, free sources and can change or
  fail without notice. The Forex Factory feed covers the current week only.
- Elliott wave counts are a rule-based reading, not a fact. Always look at the alternative
  counts and the invalidation level.
- Zone scores measure how many independent levels coincide, not how likely a reversal is.
- AI probabilities labelled *estimate* are the model's judgement, not market data.

## License

MIT — see [LICENSE](LICENSE).
