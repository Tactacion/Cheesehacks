"""Unit tests for RL/RL.py: replay buffer, actor/critic networks and small helpers.

Shape and bounds checks only; nothing is trained to convergence.
"""
import random
from datetime import datetime

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def transition(i, state_dim=4):
    return (np.full(state_dim, i, dtype=float), np.array([i / 10]), float(i), np.full(state_dim, i + 1, dtype=float))


# --- ReplayBuffer -----------------------------------------------------------------------

def test_sample_returns_batched_arrays(rl):
    buf = rl.ReplayBuffer()
    for i in range(10):
        buf.add(transition(i))
    s, a, r, s2 = buf.sample(4)
    assert s.shape == (4, 4) and a.shape == (4, 1) and r.shape == (4, 1) and s2.shape == (4, 4)


def test_sample_keeps_each_transition_together(rl):
    """Rows of the four arrays must come from the same transition."""
    buf = rl.ReplayBuffer()
    for i in range(20):
        buf.add(transition(i))
    random.seed(0)
    s, a, r, s2 = buf.sample(8)
    assert np.allclose(s[:, 0], r[:, 0])
    assert np.allclose(s2[:, 0], r[:, 0] + 1)
    assert np.allclose(a[:, 0], r[:, 0] / 10)


def test_full_buffer_evicts_oldest_first(rl):
    buf = rl.ReplayBuffer(max_size=3)
    for i in range(5):
        buf.add(transition(i))
    assert [t[2] for t in buf.storage] == [2.0, 3.0, 4.0]


def test_sampling_more_than_stored_raises(rl):
    buf = rl.ReplayBuffer()
    buf.add(transition(0))
    with pytest.raises(ValueError):
        buf.sample(2)


def test_sampling_from_empty_buffer_raises(rl):
    with pytest.raises(ValueError):
        rl.ReplayBuffer().sample(1)


# --- Actor / Critic ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_action", [1.0, 2.5])
def test_actor_output_shape_and_bounds(rl, max_action):
    """tanh squashing keeps every action inside [-max_action, max_action], even for huge inputs."""
    torch.manual_seed(0)
    actor = rl.Actor(state_dim=4, action_dim=2, max_action=max_action)
    out = actor(torch.randn(16, 4) * 1000)
    assert out.shape == (16, 2)
    assert out.abs().max().item() <= max_action


def test_critic_returns_one_q_value_per_pair(rl):
    critic = rl.Critic(state_dim=4, action_dim=2)
    assert critic(torch.randn(5, 4), torch.randn(5, 2)).shape == (5, 1)


# --- DDPG --------------------------------------------------------------------------------------

def test_targets_start_as_copies_of_the_online_networks(rl):
    agent = rl.DDPG(4, 1, 1.0)
    for p, t in zip(agent.actor.parameters(), agent.actor_target.parameters()):
        assert torch.equal(p, t)


def test_select_action_returns_flat_bounded_array(rl):
    agent = rl.DDPG(4, 1, 0.5)
    action = agent.select_action(np.zeros(4))
    assert action.shape == (1,) and abs(action[0]) <= 0.5


def test_train_is_a_no_op_until_a_batch_is_available(rl):
    agent = rl.DDPG(4, 1, 1.0)
    before = [p.clone() for p in agent.actor.parameters()]
    agent.memory.add(transition(0))
    agent.train(batch_size=64)
    assert all(torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))


def test_one_training_step_moves_targets_softly(rl):
    """Soft update: target = 0.001 * online + 0.999 * target, so targets move, but only a little."""
    torch.manual_seed(0)
    random.seed(0)
    agent = rl.DDPG(4, 1, 1.0)
    for i in range(8):
        agent.memory.add(transition(i))
    target_before = [p.clone() for p in agent.critic_target.parameters()]
    agent.train(batch_size=8)
    deltas = [(a - b).abs().max().item() for a, b in zip(agent.critic_target.parameters(), target_before)]
    assert max(deltas) > 0
    assert max(deltas) < 0.01


# --- helpers -------------------------------------------------------------------------------------

def test_get_state_normalises_inputs(rl):
    ev = rl.OptimizedEVCharging()
    state = ev.get_state(datetime(2026, 1, 1, 12), load=50, efficiency=90, renewable_ratio=0.3)
    assert np.allclose(state, [0.5, 0.5, 0.9, 0.3])


def test_renewable_availability_scales_capacity_by_weather(rl):
    w = rl.WeatherAwareOptimizer()
    assert w.predict_renewable_availability(["clear", "rainy", "snow"], 100).tolist() == [100.0, 60.0, 40.0]
    with pytest.raises(KeyError):
        w.predict_renewable_availability(["hail"], 100)


def test_v2g_windows_need_charge_above_floor_and_high_demand(rl):
    """Discharge only when battery > 20% and demand > 80%; the amount offered is the charge above 20%."""
    v2g = rl.V2GOptimizer()
    windows = v2g.calculate_v2g_potential([0.9, 0.9, 0.1, 0.5], [0.9, 0.5, 0.95, 0.81])
    assert [(t, round(x, 6)) for t, x in windows] == [(0, 0.7), (3, 0.3)]


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="BUG: EnhancedEVAnalytics() builds PriceOptimizer, whose __init__ calls a "
                          "_build_lstm_model method that does not exist")
def test_enhanced_analytics_can_be_constructed(rl):
    rl.EnhancedEVAnalytics()
