"""
adaptive_agent.py — Stateful Q-Learning kicker trained via curriculum.

Training pipeline:
    1. Load payoff matrix from real European penalty data (rl_environmet.py)
    2. Train StatefulQLearningAgent against CurriculumKeeper
       (Random → StochasticCopycat → Adversarial → Statistical)
    3. Evaluate greedy policy against each keeper individually
    4. Print learned policy analysis + confidence intervals
    5. Save learning curve graph
"""

import numpy as np
import random
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

from rl_environmet import HyperParameters, PenaltyKickEnvironment
from keepers import (
    RandomKeeper, StochasticCopycatKeeper,
    StatisticalKeeper, AdversarialKeeper, CurriculumKeeper,
)


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class StatefulQLearningAgent:
    """
    Q-Learning kicker whose state is the previous shot direction.

    State space  : {None, 0, 1, 2}  (None = start of sequence)
    Action space : {0=Left, 1=Center, 2=Right}

    The Markov assumption: keeper behaviour is influenced by the kicker's
    most recent shot (Copycat Bias). Stateful memory lets the agent exploit
    this without being hand-coded to do so.
    """

    def __init__(self, actions,
                 learning_rate=HyperParameters.LEARNING_RATE,
                 discount_factor=HyperParameters.DISCOUNT_FACTOR,
                 epsilon=1.0):
        self.actions = actions
        self.q_table = {s: {a: 0.0 for a in actions} for s in actions + [None]}
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = HyperParameters.EPSILON_DECAY
        self.epsilon_min = HyperParameters.EPSILON_MIN

    def choose_action(self, state):
        """Epsilon-greedy selection."""
        if random.random() < self.epsilon:
            return random.choice(self.actions)
        q = self.q_table[state]
        max_q = max(q.values())
        return random.choice([a for a, v in q.items() if v == max_q])

    def choose_greedy(self, state):
        """Pure exploitation — used at evaluation time."""
        q = self.q_table[state]
        max_q = max(q.values())
        return random.choice([a for a, v in q.items() if v == max_q])

    def learn(self, state, action, reward, next_state):
        """Bellman update."""
        best_next = max(self.q_table[next_state].values())
        cur = self.q_table[state][action]
        self.q_table[state][action] = cur + self.lr * (
            reward + self.gamma * best_next - cur
        )
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def wilson_ci(wins, confidence=0.95):
    """Wilson score confidence interval for binary outcomes."""
    n = len(wins)
    p = sum(wins) / n
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    center = (p + z**2 / (2*n)) / (1 + z**2 / n)
    margin = z * np.sqrt((p*(1-p) + z**2/(4*n)) / n) / (1 + z**2 / n)
    return p, max(0.0, center - margin), min(1.0, center + margin)


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------

ACTION_NAMES = {0: 'Left', 1: 'Center', 2: 'Right', None: 'Start'}


def analyze_learned_policy(kicker):
    print("\n" + "="*62)
    print("  LEARNED POLICY ANALYSIS")
    print("="*62)

    for state in [None, 0, 1, 2]:
        label = ACTION_NAMES[state]
        print(f"\n  State: last shot was {label}")
        print(f"  {'Action':<10} {'Q-Value':>9}   Preference bar")
        print("  " + "-" * 52)
        q = kicker.q_table[state]
        sorted_q = sorted(q.items(), key=lambda x: x[1], reverse=True)
        max_q = sorted_q[0][1]
        for action, val in sorted_q:
            norm = val / (abs(max_q) + 1e-9)
            bar = "█" * max(0, int(norm * 22))
            best = "  <- BEST" if val == max_q else ""
            print(f"  {ACTION_NAMES[action]:<10} {val:>9.3f}   {bar}{best}")

    print("\n" + "="*62)
    print("  COPYCAT BIAS EXPLOITATION")
    print("="*62)
    for state in [0, 1, 2]:
        best = max(kicker.q_table[state], key=kicker.q_table[state].get)
        arrow = "avoids repeat" if best != state else "stays put"
        print(f"  Keeper saved {ACTION_NAMES[state]:<7} -> agent shoots {ACTION_NAMES[best]:<7} ({arrow})")

    variances = [np.var(list(kicker.q_table[s].values())) for s in [0, 1, 2]]
    avg_var = np.mean(variances)
    print(f"\n  Avg Q-value variance: {avg_var:.4f} "
          f"({'strong' if avg_var > 0.05 else 'weak'} directional preferences)")


def evaluate_against_keeper(kicker, payoff_matrix, keeper, episodes=3000):
    """Run greedy policy against a single keeper; return win list."""
    actions = [0, 1, 2]
    keeper.reset()
    wins = []
    prev = None
    for _ in range(episodes):
        k_act = kicker.choose_greedy(prev)
        kp_act = keeper(prev, [])
        p = payoff_matrix[k_act][kp_act]
        goal = random.random() < p
        wins.append(int(goal))
        prev = k_act
    return wins


def print_evaluation_table(results):
    """results: list of (keeper_name, wins_list)"""
    print("\n" + "="*62)
    print("  EVALUATION vs EACH KEEPER (greedy policy, 3000 eps each)")
    print("="*62)
    print(f"  {'Keeper':<22} {'Win Rate':>9}   95% CI               Bar")
    print("  " + "-" * 58)
    for name, wins in results:
        p, lo, hi = wilson_ci(wins)
        bar_n = int(p * 36)
        bar = "█" * bar_n + "░" * (36 - bar_n)
        print(f"  {name:<22} {p*100:>8.1f}%   [{lo*100:.1f}%, {hi*100:.1f}%]   {bar}")


def compare_to_baselines(agent_rate, ci_lo, ci_hi):
    print("\n" + "="*62)
    print("  COMPARISON TO BASELINES (curriculum training)")
    print("="*62)
    baselines = [
        ("Random kicker",            0.50),
        ("Optimal memoryless (L/R)", 0.72),
        ("Curriculum-trained agent", agent_rate),
    ]
    for label, rate in baselines:
        bar_n = int(rate * 38)
        bar = "█" * bar_n + "░" * (38 - bar_n)
        pp = (rate - 0.50) * 100
        print(f"  {label:<28} {bar} {rate*100:.1f}% (+{pp:.1f}pp)")
    print(f"\n  95% CI: [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

PHASE_COLORS = {
    "Random":            "#94a3b8",
    "Stochastic Copycat":"#60a5fa",
    "Adversarial":       "#f97316",
    "Statistical":       "#a78bfa",
}
PHASE_BOUNDARIES = [0.00, 0.25, 0.50, 0.75, 1.00]
PHASE_NAMES      = ["Random", "Stochastic Copycat", "Adversarial", "Statistical"]


def plot_learning_curve(win_history, episodes):
    window = 500
    rolling = [
        sum(win_history[i: i+window]) / window
        for i in range(len(win_history) - window + 1)
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Shade curriculum phases
    for i, (name, start_f, end_f) in enumerate(
        zip(PHASE_NAMES, PHASE_BOUNDARIES, PHASE_BOUNDARIES[1:])
    ):
        ax.axvspan(start_f * len(rolling), end_f * len(rolling),
                   alpha=0.10, color=PHASE_COLORS[name], label=f"Phase: {name}")

    ax.plot(rolling, color='#1d4ed8', linewidth=2, label='Agent win rate (rolling 500)')
    ax.axhline(0.72, color='red',  linestyle='--', linewidth=1.3, label='Optimal memoryless (~72%)')
    ax.axhline(0.50, color='gray', linestyle=':',  linewidth=1.1, label='Random kicker (50%)')

    ax.set_title('Curriculum RL Training: Random → Copycat → Adversarial → Statistical',
                 fontsize=13, pad=14)
    ax.set_xlabel(f'Training Episode (rolling window: {window})', fontsize=11)
    ax.set_ylabel('Conversion Rate', fontsize=11)
    ax.set_ylim(0.3, 1.05)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    plt.savefig('rl_learning_curve.png', dpi=300)
    print("  Saved graph as 'rl_learning_curve.png'")
    plt.show()


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_adaptive_agent(episodes=HyperParameters.TRAINING_EPISODES):
    print("Training Stateful RL Kicker — Curriculum Mode\n")

    env = PenaltyKickEnvironment('kaggle_penalties.csv')
    env.display_matrix()

    payoff_matrix = env.payoff_matrix
    actions = [0, 1, 2]

    kicker  = StatefulQLearningAgent(actions)
    keeper  = CurriculumKeeper(total_episodes=episodes)

    goals       = 0
    prev        = None
    win_history = []

    phase_log = {name: [] for name in PHASE_NAMES}

    for ep in range(episodes):
        k_act  = kicker.choose_action(prev)
        kp_act = keeper(prev, [])
        p      = payoff_matrix[k_act][kp_act]
        goal   = 1 if random.random() < p else 0

        reward = 1.0 if goal else -1.0
        goals += goal
        win_history.append(goal)
        phase_log[keeper.current_phase_name].append(goal)

        kicker.learn(prev, k_act, reward, k_act)
        prev = k_act

    # --- Results ---
    train_rate = goals / episodes
    p_est, ci_lo, ci_hi = wilson_ci(win_history)

    print(f"\n{'='*62}")
    print("  TRAINING RESULTS")
    print(f"{'='*62}")
    print(f"  Episodes   : {episodes:,}")
    print(f"  Win rate   : {train_rate*100:.2f}%")
    print(f"  95% CI     : [{ci_lo*100:.1f}%, {ci_hi*100:.1f}%]")

    print(f"\n  Win rate by curriculum phase:")
    for name, wins in phase_log.items():
        if wins:
            r = sum(wins)/len(wins)
            print(f"    {name:<22}: {r*100:.1f}%  (n={len(wins):,})")

    # --- Per-keeper evaluation ---
    keepers_eval = [
        ("Random",             RandomKeeper()),
        ("Stochastic Copycat", StochasticCopycatKeeper()),
        ("Adversarial",        AdversarialKeeper()),
        ("Statistical",        StatisticalKeeper()),
    ]
    eval_results = []
    for name, k in keepers_eval:
        wins = evaluate_against_keeper(kicker, payoff_matrix, k)
        eval_results.append((name, wins))

    print_evaluation_table(eval_results)

    # Overall mean across all keepers
    all_wins = [w for _, wins in eval_results for w in wins]
    overall_p, overall_lo, overall_hi = wilson_ci(all_wins)
    compare_to_baselines(overall_p, overall_lo, overall_hi)

    # --- Policy + graph ---
    analyze_learned_policy(kicker)

    print("\nGenerating learning curve graph...")
    plot_learning_curve(win_history, episodes)

    return kicker, payoff_matrix


if __name__ == "__main__":
    train_adaptive_agent()
