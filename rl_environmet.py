import pandas as pd
import numpy as np
import warnings


class HyperParameters:
    MIN_SAMPLE_SIZE = 10
    LEARNING_RATE = 0.1
    DISCOUNT_FACTOR = 0.9
    EPSILON_DECAY = 0.9995
    EPSILON_MIN = 0.01
    TRAINING_EPISODES = 20000


class PenaltyKickEnvironment:
    def __init__(self, data_path):
        """
        Initializes the RL Environment from a cleaned European penalty dataset.

        Builds a 3x3 payoff matrix where:
            Matrix[i][j] = P(Goal | Kicker shoots direction i, Goalie dives direction j)

        Assumptions:
            - Data is pre-cleaned (no temporal drift accounted for)
            - Cells with n < MIN_SAMPLE_SIZE fall back to direction-level aggregation
            - Directions are encoded as L/C/R -> Left/Center/Right
        """
        try:
            self.df = pd.read_csv(data_path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Data file '{data_path}' not found. "
                "Download from Kaggle and place it in the project root."
            )

        self.actions = ['Left', 'Center', 'Right']
        self.df.columns = self.df.columns.str.strip()

        print("Processing European Penalties Dataset...")

        direction_map = {'L': 'Left', 'C': 'Center', 'R': 'Right'}
        self.df['kick_direction'] = self.df['Kicker_Side'].astype(str).str.strip().map(direction_map)
        self.df['goalie_action'] = self.df['Goalie_Side'].astype(str).str.strip().map(direction_map)
        self.df['scored'] = pd.to_numeric(self.df['Outcome'], errors='coerce')
        self.df = self.df.dropna(subset=['kick_direction', 'goalie_action', 'scored'])

        print(f"   Loaded {len(self.df)} valid penalty kicks.\n")

        self.payoff_matrix, self.sample_counts = self._build_payoff_matrix()

    def _build_payoff_matrix(self):
        """
        Build a 3x3 payoff matrix with transparent sample-size handling.

        Strategy:
            - n >= MIN_SAMPLE_SIZE  -> use cell mean directly
            - 0 < n < MIN_SAMPLE_SIZE -> use direction-level aggregation
            - n == 0                -> use 0.5 (maximum-uncertainty prior)

        Returns:
            matrix (np.ndarray): 3x3 goal probability matrix
            sample_counts (np.ndarray): 3x3 raw sample sizes per cell
        """
        MIN_N = HyperParameters.MIN_SAMPLE_SIZE
        matrix = np.zeros((3, 3))
        sample_counts = np.zeros((3, 3))
        sparse_cells = []

        for i, kick_dir in enumerate(self.actions):
            for j, keep_dir in enumerate(self.actions):
                scenario = self.df[
                    (self.df['kick_direction'] == kick_dir) &
                    (self.df['goalie_action'] == keep_dir)
                ]
                n = len(scenario)
                sample_counts[i][j] = n

                if n >= MIN_N:
                    matrix[i][j] = round(scenario['scored'].mean(), 3)
                elif n > 0:
                    agg_rate = self.df[self.df['kick_direction'] == kick_dir]['scored'].mean()
                    matrix[i][j] = round(agg_rate, 3)
                    sparse_cells.append((kick_dir, keep_dir, n))
                else:
                    matrix[i][j] = 0.5
                    sparse_cells.append((kick_dir, keep_dir, 0))

        if sparse_cells:
            warnings.warn(
                f"\n{len(sparse_cells)} cell(s) had n < {MIN_N} -- used aggregated fallback:\n"
                + "\n".join(f"   Kick {k} vs Keep {g}: n={n}" for k, g, n in sparse_cells),
                UserWarning, stacklevel=2
            )

        return matrix, sample_counts

    def display_matrix(self):
        """Print the payoff matrix with sample sizes for transparency."""
        print("\n=== KICKER PAYOFF MATRIX (P(Goal)) ===")
        print(f"{'Kicker / Goalie':<15} {'Left':<18} {'Center':<18} {'Right':<18}")
        print("-" * 70)

        for i, kick_dir in enumerate(self.actions):
            row_vals = []
            for j in range(3):
                n = int(self.sample_counts[i][j])
                val = self.payoff_matrix[i][j]
                flag = "(*)" if n < HyperParameters.MIN_SAMPLE_SIZE else ""
                row_vals.append(f"{val:.2f} (n={n}){flag}")
            print(f"{kick_dir:<15} {row_vals[0]:<18} {row_vals[1]:<18} {row_vals[2]:<18}")

        print(f"\nTotal penalties processed : {len(self.df)}")
        print(f"Min sample size per cell  : {int(self.sample_counts.min())}")
        print(f"(*) = n < {HyperParameters.MIN_SAMPLE_SIZE}, value estimated via direction-level aggregation")

    def get_confidence_bounds(self, alpha=0.05):
        """
        Return Wilson score confidence intervals for each cell.

        Args:
            alpha: Significance level (default 0.05 -> 95% CI)

        Returns:
            lower (np.ndarray): Lower bound, shape (3, 3)
            upper (np.ndarray): Upper bound, shape (3, 3)
        """
        from scipy import stats
        z = stats.norm.ppf(1 - alpha / 2)
        p = self.payoff_matrix
        n = np.maximum(self.sample_counts, 1)

        center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / (1 + z**2 / n)
        return np.clip(center - margin, 0, 1), np.clip(center + margin, 0, 1)


if __name__ == "__main__":
    env = PenaltyKickEnvironment('kaggle_penalties.csv')
    env.display_matrix()

    lower, upper = env.get_confidence_bounds()
    print("\n=== 95% CONFIDENCE INTERVALS (Wilson Score) ===")
    print(f"{'Kicker / Goalie':<15} {'Left':<22} {'Center':<22} {'Right':<22}")
    print("-" * 82)
    for i, kick_dir in enumerate(env.actions):
        row = [f"[{lower[i][j]:.2f}, {upper[i][j]:.2f}]" for j in range(3)]
        print(f"{kick_dir:<15} {row[0]:<22} {row[1]:<22} {row[2]:<22}")
