Project - EVnergy for Cheeshacks

## Running the tests

```bash
pip install numpy pandas matplotlib seaborn torch pytest
python -m pytest tests
```

**Covered:** `RL/RL.py`: `ReplayBuffer` (batch shapes, transitions kept together, FIFO eviction, over-sampling and
empty-buffer errors), `Actor`/`Critic` output shapes and the `max_action` bound, DDPG target initialisation, the
no-op-until-a-batch rule and the soft target update, `OptimizedEVCharging.get_state`, `WeatherAwareOptimizer`,
`V2GOptimizer`. Also `generate_sample_data` in both files (structure, `num_days`, `num_days=0`, deterministic series).

**Known bug, pinned as strict `xfail`:** `EnhancedEVAnalytics()` can't be constructed, because `PriceOptimizer.__init__` calls a
missing `_build_lstm_model`. `GridBalancer`, `UserBehaviorLearner` and `BatteryHealthOptimizer` also call undefined methods.

**Not covered:** the `_plot_*` dashboard methods only draw on matplotlib axes and return nothing, so an assertion that
they ran would test nothing. Image-comparison tests would be the real option. `5.py` is not covered.
