# ⚽ Penalty Kicks AI — Reinforcement Learning meets Game Theory

A Q-Learning agent trained on **482 real European penalty kicks** to exploit goalkeeper behavioural patterns. Built as a practical validation of Chiappori et al. (2002)'s game theory predictions — then pushed further with curriculum training across four distinct goalkeeper personalities.

---

## 🎯 The Core Idea

Game theory predicts that optimal penalty shootout play is **random** (Nash equilibrium: p* = q* = 0.5). But real goalkeepers aren't game-theoretically optimal — they exhibit **Copycat Bias**: a tendency to dive in the same direction as the previous kick.

This project asks: *can a stateful RL agent discover and exploit that bias purely through trial and error?*

**Answer: yes — and it generalises across multiple keeper strategies.**

---

## 📊 Results

| Evaluation | Win Rate | 95% CI |
|---|---|---|
| vs Random Keeper | 87.5% | [86.3%, 88.6%] |
| vs Stochastic Copycat (70%) | 89.3% | [88.1%, 90.4%] |
| vs Adversarial Keeper | 88.6% | [87.4%, 89.7%] |
| vs Statistical Keeper | 94.7% | [93.8%, 95.4%] |
| **Overall (all keepers)** | **90.0%** | **[89.5%, 90.5%]** |

Baseline comparisons:

| Strategy | Win Rate | vs Random |
|---|---|---|
| Random kicker | 50.0% | — |
| Optimal memoryless (50/50 L-R) | 72.0% | +22pp |
| **This agent (curriculum trained)** | **90.0%** | **+40pp** |

---

## 🧠 What the Agent Learned

The Q-table converges to a clear anti-copycat strategy:

```
Keeper last saved Left   → agent shoots Center (avoids repeat)
Keeper last saved Center → agent shoots Right  (avoids repeat)
Keeper last saved Right  → agent shoots Center (avoids repeat)
```

Average Q-value variance across states: **0.20** — confirming the agent developed strong, memory-dependent directional preferences rather than collapsing to a memoryless policy.

---

## 🏋️ Curriculum Training

The key engineering decision: instead of training against a single fixed keeper, the agent trains through **four sequential phases**, each exposing it to a different challenge.

```
Episodes 0–25%    RandomKeeper           → free exploration, no pattern
Episodes 25–50%   StochasticCopycatKeeper → learn to detect noisy bias (70% copy rate)
Episodes 50–75%   AdversarialKeeper       → learn to vary shots (keeper tracks your frequency)
Episodes 75–100%  StatisticalKeeper       → learn payoff matrix structure
```

This prevents the agent overfitting to a single opponent and forces it to learn a **generalised strategy** — the same way a real penalty taker faces different goalkeeper styles across a career.

Win rate progression across phases:

| Phase | Keeper | Win Rate |
|---|---|---|
| 1 | Random | 89.0% |
| 2 | Stochastic Copycat | 90.6% |
| 3 | Adversarial | 91.8% |
| 4 | Statistical | 94.3% |

---

## 📐 Theoretical Grounding

This project extends [Chiappori, Levitt & Groseclose (2002)](https://www.aeaweb.org/articles?id=10.1257/00028280260344678) — the landmark paper establishing penalty kicks as a real-world test of mixed-strategy Nash equilibrium.

Their prediction: rational players should randomise (p* = q* = 0.5).
Our finding: against a biased opponent, a stateful agent achieves **90%** — because real keepers are not rational in the game-theoretic sense.

The payoff matrix is derived directly from the data:

| Kicker \ Keeper | Left | Center | Right |
|---|---|---|---|
| **Left** | 0.66 (n=111) | 0.81 (n=4)* | 0.96 (n=114) |
| **Center** | 0.93 (n=30) | 0.91 (n=2)* | 0.95 (n=22) |
| **Right** | 0.95 (n=111) | 0.83 (n=6)* | 0.66 (n=82) |

*Sparse cells (n < 10) use direction-level aggregation as fallback. Wilson score 95% CIs available via `env.get_confidence_bounds()`.

---

## 🗂️ Project Structure

| File | Purpose |
|---|---|
| `rl_environmet.py` | Loads data, builds payoff matrix with sample-size tracking and Wilson CIs |
| `keepers.py` | Four goalkeeper personalities: Random, Stochastic Copycat, Adversarial, Curriculum |
| `adaptive_agent.py` | Stateful Q-Learning agent + curriculum training loop + evaluation |
| `app.py` | Interactive Streamlit shootout game |
| `test_project.py` | 18-test suite covering environment, agent, statistics, and all keepers |
| `kaggle_penalties.csv` | 482 real European penalty kicks (raw data) |

---

## ⚡ Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Verify the payoff matrix
python rl_environmet.py

# Train the agent (generates rl_learning_curve.png)
python adaptive_agent.py

# Run the interactive game
streamlit run app.py

# Run the test suite
python test_project.py
```

---

## 🔬 Technical Stack

- **Reinforcement Learning** — Tabular Q-Learning with epsilon-greedy exploration and Bellman updates
- **Game Theory** — Zero-sum payoff matrix derived from real data; Nash equilibrium as baseline
- **Statistics** — Wilson score confidence intervals; holdout evaluation to check for overfit
- **Data** — 482 European penalty kicks, 3-direction encoding (L/C/R), cleaned and validated
- **App** — Streamlit with real-time pattern detection and shot analytics

---

## 📈 Future Work

- Deep Q-Network (DQN) with richer state: last N shots, score differential, match minute
- Multi-agent RL: train keeper and kicker simultaneously toward Nash equilibrium
- Real goalkeeper profiles: per-player bias data for Alisson, Neuer, etc.
- Deploy to Streamlit Cloud for public access
