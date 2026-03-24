"""
Unit tests for the Penalty AI project.
Run with: python test_project.py
"""
import warnings
import random
import numpy as np

from rl_environmet import PenaltyKickEnvironment, HyperParameters
from adaptive_agent import StatefulQLearningAgent, wilson_ci
from keepers import (
    RandomKeeper, StochasticCopycatKeeper,
    StatisticalKeeper, AdversarialKeeper, CurriculumKeeper,
    PAYOFF_MATRIX, BEST_SAVE_DIRECTION,
)

DATA_PATH = 'kaggle_penalties.csv'


# ---------------------------------------------------------------------------
# Environment tests
# ---------------------------------------------------------------------------

def test_payoff_matrix_validity():
    """All matrix values must be valid probabilities in [0, 1]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = PenaltyKickEnvironment(DATA_PATH)
    m = env.payoff_matrix
    assert (m >= 0).all() and (m <= 1).all(), \
        f"Out-of-range values: min={m.min():.3f}, max={m.max():.3f}"
    print("  PASS  payoff_matrix_validity")


def test_payoff_matrix_diagonal():
    """Well-sampled diagonal cells should be below 0.75 (keeper in right place)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = PenaltyKickEnvironment(DATA_PATH)
    m = env.payoff_matrix
    assert m[0, 0] < 0.75, f"Left-Left rate too high: {m[0,0]:.2f}"
    assert m[2, 2] < 0.75, f"Right-Right rate too high: {m[2,2]:.2f}"
    print("  PASS  payoff_matrix_diagonal")


def test_payoff_matrix_mismatches():
    """Well-sampled cross-direction cells should favour the kicker (> 0.80)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = PenaltyKickEnvironment(DATA_PATH)
    m = env.payoff_matrix
    assert m[0, 2] > 0.80, f"Left vs Right too low: {m[0,2]:.2f}"
    assert m[2, 0] > 0.80, f"Right vs Left too low: {m[2,0]:.2f}"
    print("  PASS  payoff_matrix_mismatches")


def test_sample_counts_shape():
    """Sample count matrix must be 3×3 and non-negative."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = PenaltyKickEnvironment(DATA_PATH)
    sc = env.sample_counts
    assert sc.shape == (3, 3)
    assert (sc >= 0).all()
    print("  PASS  sample_counts_shape")


def test_total_sample_count():
    """Sum of all cells must equal total processed rows."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env = PenaltyKickEnvironment(DATA_PATH)
    assert int(env.sample_counts.sum()) == len(env.df)
    print("  PASS  total_sample_count")


# ---------------------------------------------------------------------------
# Agent tests
# ---------------------------------------------------------------------------

def test_agent_initialization():
    """All Q-values should start at 0.0."""
    agent = StatefulQLearningAgent([0, 1, 2])
    for state_actions in agent.q_table.values():
        for q in state_actions.values():
            assert q == 0.0
    print("  PASS  agent_initialization")


def test_agent_q_update_positive_reward():
    """Positive reward must increase Q-value from 0."""
    agent = StatefulQLearningAgent([0, 1, 2])
    agent.learn(state=0, action=1, reward=1.0, next_state=2)
    assert agent.q_table[0][1] > 0.0
    print("  PASS  agent_q_update_positive_reward")


def test_agent_q_update_negative_reward():
    """Negative reward must decrease Q-value from 0."""
    agent = StatefulQLearningAgent([0, 1, 2])
    agent.learn(state=0, action=1, reward=-1.0, next_state=2)
    assert agent.q_table[0][1] < 0.0
    print("  PASS  agent_q_update_negative_reward")


def test_epsilon_decay():
    """Epsilon must decay but not below epsilon_min."""
    agent = StatefulQLearningAgent([0, 1, 2])
    initial = agent.epsilon
    for _ in range(500):
        agent.learn(0, 0, 1.0, 1)
    assert agent.epsilon < initial
    assert agent.epsilon >= agent.epsilon_min
    print("  PASS  epsilon_decay")


def test_greedy_vs_epsilon():
    """Greedy action selection must not use epsilon."""
    agent = StatefulQLearningAgent([0, 1, 2])
    agent.q_table[0][2] = 99.0   # make action 2 clearly best
    agent.epsilon = 1.0           # force exploration if choose_action used
    for _ in range(20):
        assert agent.choose_greedy(0) == 2, "Greedy should always pick best Q"
    print("  PASS  greedy_vs_epsilon")


# ---------------------------------------------------------------------------
# Statistics tests
# ---------------------------------------------------------------------------

def test_wilson_ci_bounds():
    """CI must satisfy 0 <= lo <= p <= hi <= 1."""
    wins = [random.randint(0, 1) for _ in range(1000)]
    p, lo, hi = wilson_ci(wins)
    assert 0 <= lo <= p <= hi <= 1
    print("  PASS  wilson_ci_bounds")


def test_wilson_ci_narrower_with_more_data():
    """Larger sample must produce narrower CI."""
    _, lo_s, hi_s = wilson_ci([1]*50  + [0]*50)
    _, lo_l, hi_l = wilson_ci([1]*500 + [0]*500)
    assert (hi_s - lo_s) > (hi_l - lo_l)
    print("  PASS  wilson_ci_narrower_with_more_data")


# ---------------------------------------------------------------------------
# Keeper tests
# ---------------------------------------------------------------------------

def test_random_keeper_coverage():
    """RandomKeeper must return all three actions over enough trials."""
    k = RandomKeeper()
    results = {k(None, []) for _ in range(300)}
    assert results == {0, 1, 2}, f"Missing actions: {results}"
    print("  PASS  random_keeper_coverage")


def test_stochastic_copycat_bias():
    """StochasticCopycatKeeper must copy last action > 50% of the time."""
    k = StochasticCopycatKeeper(copy_prob=0.70)
    copies = sum(k(1, []) == 1 for _ in range(500))
    assert copies > 250, f"Copy rate too low: {copies}/500"
    print("  PASS  stochastic_copycat_bias")


def test_statistical_keeper_consistency():
    """StatisticalKeeper must always return the same (best-save) direction."""
    k = StatisticalKeeper()
    actions = {k(prev, []) for prev in [None, 0, 1, 2]}
    assert actions == {BEST_SAVE_DIRECTION}, f"Inconsistent actions: {actions}"
    print("  PASS  statistical_keeper_consistency")


def test_adversarial_keeper_exploits_pattern():
    """AdversarialKeeper must switch to exploiting after enough data."""
    k = AdversarialKeeper(exploit_after=5)
    # Feed it 10 Left shots (action 0)
    for i in range(10):
        k(0, [])
    # Now it should mostly dive Left (action 0)
    dives = [k(0, []) for _ in range(100)]
    left_count = dives.count(0)
    assert left_count > 60, f"Adversarial keeper not exploiting Left enough: {left_count}/100"
    print("  PASS  adversarial_keeper_exploits_pattern")


def test_adversarial_keeper_reset():
    """After reset, AdversarialKeeper must behave randomly again."""
    k = AdversarialKeeper(exploit_after=5)
    for _ in range(20):
        k(0, [])     # build up Left bias
    k.reset()
    dives = [k(None, []) for _ in range(200)]
    unique = len(set(dives))
    assert unique == 3, "After reset, keeper should explore all directions"
    print("  PASS  adversarial_keeper_reset")


def test_curriculum_phase_progression():
    """CurriculumKeeper must change its active keeper across episodes."""
    total = 400
    k = CurriculumKeeper(total_episodes=total)
    phase_names = set()
    for _ in range(total):
        k(None, [])
        phase_names.add(k.current_phase_name)
    assert len(phase_names) > 1, f"Curriculum only saw phase(s): {phase_names}"
    print("  PASS  curriculum_phase_progression")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running Penalty AI test suite...\n")

    tests = [
        # Environment
        test_payoff_matrix_validity,
        test_payoff_matrix_diagonal,
        test_payoff_matrix_mismatches,
        test_sample_counts_shape,
        test_total_sample_count,
        # Agent
        test_agent_initialization,
        test_agent_q_update_positive_reward,
        test_agent_q_update_negative_reward,
        test_epsilon_decay,
        test_greedy_vs_epsilon,
        # Statistics
        test_wilson_ci_bounds,
        test_wilson_ci_narrower_with_more_data,
        # Keepers
        test_random_keeper_coverage,
        test_stochastic_copycat_bias,
        test_statistical_keeper_consistency,
        test_adversarial_keeper_exploits_pattern,
        test_adversarial_keeper_reset,
        test_curriculum_phase_progression,
    ]

    passed = failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR {t.__name__}: {e}")
            failed += 1

    print(f"\n{passed}/{passed+failed} tests passed.")
    if failed == 0:
        print("All tests passed!")
