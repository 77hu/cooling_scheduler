<h1 align="center">🔋 cooling_scheduler — VRFB Thermal Management Optimizer</h1>

<p align="center">
  <b>Rolling-horizon (MPC-style) cooling schedule optimization for a containerized all-vanadium redox flow battery, driven by a detailed thermodynamic model and dynamic programming</b><br>
  <em>42 kW / 270 kWh VRFB · real weather forecast · real time-of-use electricity price · live BMS telemetry (temperature / power / SoC)</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Optimization-Dynamic_Programming-2EAD33?logoColor=white" alt="Dynamic Programming">
  <img src="https://img.shields.io/badge/Control-Receding_Horizon_MPC-F97316?logoColor=white" alt="MPC">
  <img src="https://img.shields.io/badge/DB-PostgreSQL-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL">
</p>

<p align="center">
  <b>English</b> | <a href="cooling_scheduler_copy_copy_new_date_new/README.md">中文详细文档</a>
</p>

---

## What is cooling_scheduler?

**cooling_scheduler** is an energy-management controller that answers one question for a grid-scale **vanadium redox flow battery (VRFB)**: *given the next 24 hours of weather forecast, time-of-use electricity price, and the battery's actual charge/discharge power, when should the cooling unit run so the electrolyte stays in a safe temperature band at the lowest electricity cost?*

It combines a **detailed electro-thermal model** (3-node thermal network, Nernst open-circuit voltage, Arrhenius internal resistance, reversible entropy heat, Faradaic SoC integration, shunt self-discharge) with a **dynamic-programming optimizer** and an **hourly rolling-horizon (receding-horizon / MPC) loop**. Each hour it re-solves the 24-hour optimal cooling on/off plan from the latest measured state (electrolyte temperature, SoC, and power read live from a PostgreSQL BMS table), commits only the first action, then re-anchors on real measurements the next hour so forecast error never accumulates.

## ✨ Key Features

- 🌡️ **Physics-based thermal engine** (`thermal_model.py`, ~1059 lines) — hourly step model with solar/sol-air envelope load, ventilation hysteresis, two cooling technologies (plate heat-exchanger and EKES direct cooling with distinct COP curves), charge/discharge state machine, BMS charge-latch, and SoC boundary truncation.
- 🧮 **Dynamic-programming optimizer** (`optimizer.py`) — a 4-D state space (temperature × SoC × previous-cooling × charge-latch ≈ 13,608 states × 2 actions × 24 steps) solved by forward reachable-set pruning → backward Bellman recursion → forward policy trace; objective = cooling electricity cost + startup/shutdown penalty + temperature/SoC violation penalties. ~25 s per solve after pruning.
- 🔁 **Rolling-horizon control** (`rolling_runner.py`) — a 7-step `run_once` (re-solve, freeze commitment, safety override, latch propagation). Priority chain: **safety override (≥38 °C force-on / ≤18 °C force-off) > frozen commitment > raw DP decision**, all auditable.
- 📡 **Real-data integration** (`save_database.py`) — reads live BMS telemetry (9 electrolyte temperature channels → max, PCS power with sign-convention translation, SoC), with reconnect-on-drop resilience and stale-data handling; writes each scheduling round to an immutable audit table.
- 🛰️ **External data feeds** (`data_fetcher.py`) — Open-Meteo weather (date-aware archive/forecast dual API) and PostgreSQL time-of-use electricity price with a 3-level fallback.
- ▶️ **Live & backtest runner** (`live_runner.py`, `main_rolling.py`) — real-time mode (compute 5 min before each hour), fast-playback mode, and historical backtest against a chosen date's measured data; 5 standalone visualizations (temperature, schedule Gantt, price, cost, SoC).

## 🏗️ Architecture

```
Data layer    Open-Meteo weather · PostgreSQL electricity price · live BMS telemetry (T / P / SoC)
     ▼        (all sampled at one shared as_of timestamp each round)
Physics       thermal_model.py — 3-node thermal net + Nernst OCV + Arrhenius R + entropy heat
     ▼        + Faradaic SoC + shunt self-discharge + charge/discharge state machine
Decision      optimizer.py — DP: forward reachable-set pruning → backward Bellman → forward trace
     ▼        objective = cooling cost + startup penalty + temperature/SoC violation penalty
Rolling       rolling_runner.py — run_once (7 steps); safety override > commitment > raw DP
     ▼
Runtime       live_runner.py / main_rolling.py — hourly loop, commit first step, settle, CSV + 5 plots
```

Module dependencies are strictly bottom-up (`config ← thermal_model ← optimizer ← rolling_runner ← live_runner ← main_rolling`), so each layer is independently testable and replaceable.

## 🚀 Layout

```
cooling_scheduler/
├── cooling_scheduler_copy_copy_new_date_new/   # ★ main controller package
│   ├── config.py            # SystemConfig: 17 parameter groups + TOU price table + DB config
│   ├── thermal_model.py     # hourly electro-thermal engine
│   ├── optimizer.py         # dynamic-programming 24h optimizer
│   ├── rolling_runner.py    # rolling-horizon run_once (7 steps)
│   ├── live_runner.py       # real-time / backtest main loop
│   ├── save_database.py     # live BMS telemetry readers + result persistence
│   ├── data_fetcher.py      # Open-Meteo weather + electricity price (3-level fallback)
│   ├── main_rolling.py      # CLI entry (--live, --realtime, --once backtest)
│   ├── live_visualizer.py   # 5 standalone charts
│   ├── requirements.txt
│   └── README.md            # ★ detailed Chinese design doc (18 chapters)
└── data_collection/
    └── power_price.py       # Playwright collector: Guangdong power-exchange map prices → DB
```

## 🔧 Configuration

Database and external endpoints are read from environment variables (never hardcode credentials):

```bash
export TS_HOST=...      # PostgreSQL host
export TS_PORT=5432
export TS_USER=...
export TS_PASSWORD=...
export TS_DBNAME=energy
```

Full parameter reference (thermal, optimizer, rolling, price windows) is in `cooling_scheduler_copy_copy_new_date_new/config.py` and documented in the [Chinese design doc](cooling_scheduler_copy_copy_new_date_new/README.md).

## 🛠️ Tech Stack

`Python 3.10+` · `NumPy` · `PostgreSQL` / `psycopg2` · `pandas` · `matplotlib` · Open-Meteo API · `Playwright` (price collector) — dynamic programming, model predictive control (MPC), receding-horizon optimization, battery thermal management, vanadium redox flow battery, energy storage scheduling, time-of-use electricity arbitrage, electro-thermal modeling.

## ⚠️ Status

This is a field-integration research controller. As documented in the design doc's roadmap, several P0 items remain before production dispatch (live data-stream stability, SoC source-column fix, dispatch-schedule alignment, and a control-output path to the PLC). Real-time output currently has link-validation value; backtest and modeling are the primary uses.

## 📄 License

For learning and research purposes. © [77hu](https://github.com/77hu)

---

<p align="center">
  <sub><a href="cooling_scheduler_copy_copy_new_date_new/README.md">中文详细文档：物理模型、DP 优化器、滚动调度、真实数据接入、现场实测对照、已知问题路线图（18 章）</a></sub>
</p>
