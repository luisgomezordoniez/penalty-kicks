"""
keepers.py — Goalkeeper personalities for the Penalty AI project.

Each keeper is a callable class:
    keeper(previous_kicker_action, kicker_history) -> action (int 0/1/2)

Personalities (in increasing difficulty):
    RandomKeeper          — pure noise, no strategy
    StochasticCopycatKeeper — 70% copies last shot, 30% random (realistic)
    StatisticalKeeper     — always dives the statistically safest direction
    AdversarialKeeper     — online learner: tracks your shot distribution
                            and exploits your most frequent direction
    CurriculumKeeper      — meta-keeper used during training: cycles through
                            all personalities so the agent generalises
"""

import random
import numpy as np


ACTIONS = [0, 1, 2]   # 0=Left, 1=Center, 2=Right
ACTION_NAMES = {0: 'Left', 1: 'Center', 2: 'Right'}

# Direction-level save rates from real data (used by StatisticalKeeper)
# P(Save | keeper dives j) = 1 - mean over rows of payoff matrix col j
# Left col avg = (0.66+0.93+0.95)/3 = 0.847  -> save rate 0.153
# Center col avg = (0.81+0.91+0.83)/3 = 0.850 -> save rate 0.150
# Right col avg = (0.96+0.95+0.66)/3 = 0.857  -> save rate 0.143
# So Left is marginally best dive direction overall
PAYOFF_MATRIX = np.array([
    [0.66, 0.81, 0.96],
    [0.93, 0.91, 0.95],
    [0.95, 0.83, 0.66],
])
BEST_SAVE_DIRECTION = int(np.argmin(np.mean(PAYOFF_MATRIX, axis=0)))  # = 0 (Left)


class RandomKeeper:
    """Dives randomly — no strategy. Used as baseline."""
    name = "Random"
    description = "Dives randomly. No pattern to exploit or defend against."

    def __call__(self, previous_kicker_action, kicker_history):
        return random.choice(ACTIONS)

    def reset(self):
        pass


class StochasticCopycatKeeper:
    """
    Copies the kicker's last shot with probability `copy_prob`, otherwise random.

    More realistic than pure copycat — real goalkeepers have tendencies,
    not deterministic rules. The agent must discover the bias through
    repeated sampling rather than instant pattern-matching.
    """
    name = "Stochastic Copycat"
    description = f"Copies your last shot ~70% of the time. Realistic human bias."

    def __init__(self, copy_prob=0.70):
        self.copy_prob = copy_prob

    def __call__(self, previous_kicker_action, kicker_history):
        if previous_kicker_action is not None and random.random() < self.copy_prob:
            return previous_kicker_action
        return random.choice(ACTIONS)

    def reset(self):
        pass


class StatisticalKeeper:
    """
    Always dives in the direction with the lowest historical goal rate.

    Ignores sequential patterns — pure data-driven strategy.
    The agent cannot exploit copycat bias against this keeper;
    it must find value in the payoff matrix structure instead.
    """
    name = "Statistical"
    description = "Always dives the statistically safest direction (Left). Hard to trick."

    def __call__(self, previous_kicker_action, kicker_history):
        return BEST_SAVE_DIRECTION

    def reset(self):
        pass


class AdversarialKeeper:
    """
    Online learner: tracks kicker's shot frequency distribution and
    dives toward the kicker's most-used direction.

    Starts random (no data), then increasingly exploits predictability.
    Resets counts each episode so the agent can't rely on stale exploitation.

    This makes the problem genuinely adversarial — the keeper adapts
    to the kicker the same way the kicker adapts to the keeper.
    """
    name = "Adversarial"
    description = "Learns your shot patterns in real-time and exploits them."

    def __init__(self, exploit_after=5):
        """
        Args:
            exploit_after: minimum shots before switching from random to exploiting
        """
        self.exploit_after = exploit_after
        self.shot_counts = {0: 0, 1: 0, 2: 0}

    def __call__(self, previous_kicker_action, kicker_history):
        if previous_kicker_action is not None:
            self.shot_counts[previous_kicker_action] += 1

        total = sum(self.shot_counts.values())
        if total < self.exploit_after:
            return random.choice(ACTIONS)

        # Dive toward kicker's most frequent direction (with 80% probability)
        most_frequent = max(self.shot_counts, key=self.shot_counts.get)
        if random.random() < 0.80:
            return most_frequent
        return random.choice(ACTIONS)

    def reset(self):
        self.shot_counts = {0: 0, 1: 0, 2: 0}


class CurriculumKeeper:
    """
    Meta-keeper for training: cycles through all personalities.

    Schedule (by episode fraction):
        0%  - 25%  : RandomKeeper           (agent explores freely)
        25% - 50%  : StochasticCopycatKeeper (learns bias exploitation)
        50% - 75%  : AdversarialKeeper       (learns to vary shots)
        75% - 100% : StatisticalKeeper       (learns payoff structure)

    This exposes the agent to diverse opponent behaviour, preventing
    overfit to any single keeper strategy.
    """
    name = "Curriculum"
    description = "Cycles through Random → Copycat → Adversarial → Statistical during training."

    def __init__(self, total_episodes):
        self.total_episodes = total_episodes
        self.current_episode = 0
        self.phases = [
            (0.00, 0.25, RandomKeeper()),
            (0.25, 0.50, StochasticCopycatKeeper(copy_prob=0.70)),
            (0.50, 0.75, AdversarialKeeper(exploit_after=5)),
            (0.75, 1.00, StatisticalKeeper()),
        ]
        self._active = self.phases[0][2]

    def _get_active_keeper(self):
        frac = self.current_episode / max(self.total_episodes, 1)
        for start, end, keeper in self.phases:
            if start <= frac < end:
                return keeper
        return self.phases[-1][2]

    def __call__(self, previous_kicker_action, kicker_history):
        self.current_episode += 1
        self._active = self._get_active_keeper()
        return self._active(previous_kicker_action, kicker_history)

    def reset(self):
        for _, _, k in self.phases:
            k.reset()

    @property
    def current_phase_name(self):
        return self._active.name


if __name__ == "__main__":
    print("Keeper personalities available:")
    for cls in [RandomKeeper, StochasticCopycatKeeper, StatisticalKeeper, AdversarialKeeper, CurriculumKeeper]:
        k = cls(total_episodes=1000) if cls is CurriculumKeeper else cls()
        print(f"  {k.name:<22} — {k.description}")
