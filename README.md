# EVnergy

EV charging demo for Cheesehacks in three standalone Python scripts: a Streamlit app (`5.py`), a matplotlib dashboard (`ModernEVAnalytics.py`), and the same kind of dashboard with a DDPG agent that rescales the charging load while it trains (`RL/RL.py`). All the data is generated inside the scripts (random or synthetic) - none of it comes from a file, a database or an API.

![Overview: three standalone scripts - a Streamlit app on random demo data, a matplotlib dashboard that saves a PNG from 168 synthetic hourly points, and the same pipeline with a DDPG agent in the middle](docs/figures/overview.svg)

*Figure 1 - the three scripts side by side, each making its own data. In `5.py` only the station map and the Community page read the `EVChargePulse` data kept in `st.session_state` - the other charts draw new random numbers on every rerun.*

## Setup & Run

```
pip install streamlit numpy pandas plotly pydeck scikit-learn scipy matplotlib seaborn torch

streamlit run 5.py              # the app
python ModernEVAnalytics.py     # 7-panel dashboard -> ev_analytics_dashboard.png
python RL/RL.py                 # DDPG + 3-panel dashboard -> ev_analytics_dashboard_optimized.png
```

`streamlit run 5.py` serves the app in the browser. The other two save their PNG into the current directory and then call `plt.show()` to display the figure. Run from the repo root, they write over the committed PNGs of the same name.

There is no requirements file or start script in the repo. The package list is read off the imports, and the commands follow from the `__main__` blocks (`streamlit run` because `5.py` is a Streamlit script). None of this was re-run for this write-up.

Versions are not pinned. If the newest releases do not work, the last pins from git history are listed under Requirements.

## How It Works

### `5.py` - Streamlit app

`EVChargePulse` builds the demo data and `main()` keeps one instance per browser session in `st.session_state.ev_system`:

- 10 stations at random offsets (up to 0.1 degrees) around 40.7128, -74.0060, each with a price of 0.12-0.25 per kWh, 1-4 available ports, 4-8 total ports, a 4.0-5.0 rating and a `wait_time` of 0-30
- a 20-user leaderboard with random points and CO2 saved, plus 2 hardcoded events and 3 hardcoded tips
- a `RandomForestRegressor` fitted on 1000 random rows (4 features, target `rand * 60`, commented as charging time in minutes) - nothing calls `predict` on it

The sidebar has the page selector, a vehicle model dropdown and a battery level slider. The four pages:

- Smart Charging - three metrics (only "Current Range" is computed, `battery_level * 3.5` km), a 3D surface of random usage per weekday and hour (7 x 24), and a pydeck `ColumnLayer` map of the 10 stations
- Community - the leaderboard table, the events, the tips and a review form
- Analytics - 30 days of random energy, cost and efficiency (from 2024-01-01) as a line chart, plus random weekday and weekend curves over 24 hours
- Impact - three fixed metrics and a 12-month chart of cumulative random CO2 saved, with a random green energy share on a second y-axis

### `ModernEVAnalytics.py` - dashboard on synthetic data

`generate_sample_data()` returns 7 days of hourly points (168), starting 7 days before `datetime.now()`. Load is `50 + 30*sin(i/24*pi)` plus Gaussian noise. Efficiency, temperature, voltage, current, power factor, cost, price, emissions and renewable ratio are built the same way, each from a constant plus a sine term, noise or both. It also returns 100 battery health values drawn from a normal distribution with mean 90 and standard deviation 5.

`ModernEVAnalytics.create_dashboard()` draws 7 panels on a 3x3 `GridSpec` (`fig_size = (15, 9)`):

- top row - load profile with a 12-point rolling mean (`label='Predicted Load'` in the code) and the peak annotated
- middle row - battery health histogram, efficiency and temperature over time, cost bars with the energy price line
- bottom row - average load per hour of day, voltage and current in per-unit with the power factor, CO2 emissions and renewable ratio over time

`main()` seeds numpy with 42, saves the figure as `ev_analytics_dashboard.png` at 200 dpi and calls `plt.show()`.

### `RL/RL.py` - dashboard with a DDPG agent

Starts from the same `generate_sample_data()` (this file has its own identical copy of the function). `create_dashboard()` first sends the data through `optimize_and_plot()`, which walks the 168 points in order and trains a DDPG agent as it goes (an actor network picks the action, a critic network estimates its value).

![How RL/RL.py trains before it plots: each hourly point becomes a state, the actor picks an action, the load is scaled and scored, the transition goes into the replay buffer and a DDPG update on a batch of 64 changes the actor before the next point](docs/figures/how-it-works.svg)

*Figure 2 - one pass of the loop in `optimize_and_plot()` (`eff` is the efficiency, `ren` the renewable ratio, `change` the optimized load minus the load). Updates only start once 64 transitions are in the buffer.*

```
state          = [hour/24, load/100, efficiency/100, renewable_ratio]
a              = actor(state)                  # tanh output, in [-1, 1]
optimized_load = load * (1 + a)
reward         = efficiency/100 * renewable_ratio - abs(optimized_load - load)/100
```

- actor and critic are 3-layer MLPs (400 and 300 hidden units), each with a target copy, trained with Adam at its default settings
- replay buffer is a `deque` capped at 1,000,000 transitions - batch size 64, discount 0.99, soft target update with 0.001
- `update()` runs for every point after the first, so 167 transitions get stored. `train()` returns early until 64 are stored, which leaves 104 gradient updates per run
- the scaled loads are written back into the data dict as `optimized_loads` and plotted as the dashed curve (`label='AI-Optimized Load'`)

The figure has 3 panels (load profile with a stats box, efficiency and temperature over time, CO2 emissions and renewable ratio over time) and is saved as `ev_analytics_dashboard_optimized.png` at 300 dpi.

The rest of the file holds 11 more classes (`WeatherAwareOptimizer`, `V2GOptimizer`, `PriceOptimizer`, `GridBalancer`, `BatteryHealthOptimizer`, `FleetOptimizer`, `GeneticOptimizer`, `AdvancedDashboard`, `RealTimeOptimizer`, `UserBehaviorLearner`, `EnhancedEVAnalytics`) that `main()` does not use. Some of their methods are placeholders.

## What's In The Repo

- `5.py` - the Streamlit app
- `ModernEVAnalytics.py` - 7-panel matplotlib dashboard
- `RL/RL.py` - DDPG agent and 3-panel dashboard, plus 11 more classes that `main()` does not use
- `RL/py` - empty file
- `ev_analytics_dashboard.png`, `ev_analytics_dashboard_optimized.png` - figures saved by earlier runs (see Example)
- `docs/figures/` - the two diagrams in this README

No tests, no requirements file, no config.

## Example

The two PNGs at the repo root are saved figures from earlier runs. Nothing was re-run to make them.

![Committed output in the layout RL/RL.py draws: actual and AI-optimized load on top, efficiency and environmental impact below](ev_analytics_dashboard_optimized.png)

*Figure 3 - `ev_analytics_dashboard_optimized.png` as committed, in the 3-panel layout that `RL/RL.py` draws. The stats box reads "Load Reduction: -1.9%", which by the formula in `_plot_load_profile()` means the dashed curve averages 1.9% above the actual load in this run.*

![Committed 3-panel dashboard: load profile with a rolling-mean line, efficiency and environmental impact](ev_analytics_dashboard.png)

*Figure 4 - `ev_analytics_dashboard.png` as committed, with 3 panels. `ModernEVAnalytics.py` draws 7 into the same file name, so running it from the repo root replaces this image with a different one.*

## Optimizations Worth Doing Next (not done here)

- `RL/RL.py` `DDPG.select_action()` and the target computation in `DDPG.train()` run with autograd on and then throw the graph away (`.data`, `.detach()`). `torch.no_grad()` around both skips building it - once per point for the actor, once per update for the two target networks. Small at this size (168 points, 104 updates), and not applied because it could not be run here to confirm the numbers stay identical
- `RL/RL.py` `ReplayBuffer.sample()` calls `random.sample()` on a `deque`, where indexing away from the ends is O(n), and rebuilds the batch with `zip` and `np.array` on every step. Preallocated numpy arrays with a write index make a batch O(64) whatever the buffer size. No difference at 167 transitions - it matters once the agent is trained for long. The catch is that stored order changes when the buffer wraps, so the same random draw picks different transitions
- `RL/RL.py` `ModernEVAnalytics.create_dashboard()` trains the agent as a side effect of drawing and writes `optimized_loads` into the caller's dict, so every redraw repeats all 167 `update()` calls on the already trained agent. Running the agent once in `main()` and passing the result in makes a redraw cost one figure. Not done because it changes what `create_dashboard()` takes
- `5.py` `EVChargePulse._train_prediction_model()` fits a random forest on 1000 random rows at the start of every browser session and the model is never queried. Fitting on first use (or dropping it until there is real data) makes session start cheaper. Not done because it changes behaviour - `ml_model` would be unfitted and the numpy random stream shifts
- `5.py` `main()` rebuilds the 3D usage surface and the Analytics and Impact data from fresh `np.random` draws on every rerun of the script, so those charts change whenever a widget is touched. Building them once in `EVChargePulse` (already kept in `st.session_state`) leaves a rerun with only the drawing. Not done because the charts would stop changing, which a user can see

## Issues & Special Notes

- all data is random or synthetic - stations, leaderboard, charging history and the dashboard series are generated in the scripts, and several metrics are fixed strings (`"Saves $5.20"`, `"92% Available"`, `"1,234 kg"`)
- both dashboard scripts save to a relative file name, so a run from the repo root overwrites the committed PNGs (for `ev_analytics_dashboard.png` that replaces the committed 3-panel image with a 7-panel one, see Figure 4)
- numpy is seeded with 42 in both dashboard scripts (`RL/RL.py` seeds torch too), but timestamps start at `datetime.now()` minus 7 days and Python's `random`, which `ReplayBuffer.sample()` uses, is not seeded - the time axis and the hour-of-day panel depend on when the script runs, and two runs train on different batches
- the "Predicted Load" line in `ModernEVAnalytics.py` is a 12-point rolling mean of the actual load, not a forecast
- the sine terms are `sin(i/24 * pi)`, so the cycle in load, temperature, price and renewable ratio is 48 hours
- in `RL/RL.py` the next state comes from the pre-generated data, so an action does not change what the agent sees next
- in `5.py` the review form shows a success message and stores nothing, and the vehicle model dropdown is never read
- the station map asks for the Mapbox style `mapbox://styles/mapbox/dark-v10`. No Mapbox token is set anywhere in the repo, and whether the basemap shows up without one was not checked

## Requirements

- Python 3 with pip (no version is pinned anywhere)
- `5.py` - streamlit, numpy, pandas, plotly, pydeck, scikit-learn, scipy
- `ModernEVAnalytics.py` - numpy, pandas, matplotlib, seaborn
- `RL/RL.py` - numpy, pandas, matplotlib, torch
- two requirements files existed earlier and were deleted (`requirements2.txt` in `85323ba`, `ev_analytics/charging/requirements.txt` in `ea9790a`) - for the packages imported here they pinned streamlit 1.32.0, pandas 2.2.0, numpy 1.26.0, plotly 5.18.0, scikit-learn 1.4.0, pydeck 0.8.0, scipy 1.12.0, matplotlib 3.8.0 and seaborn 0.13.0 (torch was never listed)

A demo on synthetic data. The three scripts are independent of each other, and the DDPG agent gets one short training pass (104 updates) inside `create_dashboard()`.
