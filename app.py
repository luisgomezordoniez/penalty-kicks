import streamlit as st
import numpy as np
import random

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Penalty AI", page_icon="⚽", layout="wide")

# ---------------------------------------------------------------------------
# Payoff matrix (derived from 482 European penalties via rl_environmet.py)
# Rows = kicker direction, Cols = goalkeeper direction
# Values = P(Goal)
# ---------------------------------------------------------------------------
PAYOFF_MATRIX = np.array([
    [0.66, 0.81, 0.96],   # Kicker Left
    [0.93, 0.91, 0.95],   # Kicker Center
    [0.95, 0.83, 0.66],   # Kicker Right
])
SAMPLE_COUNTS = np.array([
    [111,   4, 114],
    [ 30,   2,  22],
    [111,   6,  82],
])
ACTIONS = ['Left', 'Center', 'Right']

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .shot-box {
    display: inline-block; width: 36px; height: 36px; line-height: 36px;
    text-align: center; border-radius: 6px; margin: 2px;
    font-weight: bold; color: white; font-size: 18px;
  }
  .goal   { background-color: #22c55e; }
  .miss   { background-color: #ef4444; }
  .empty  { background-color: #334155; border: 1px solid #475569; }
  .stat-label { font-size: 0.78rem; color: #94a3b8; margin-bottom: 2px; }
  .stat-value { font-size: 1.5rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state bootstrap
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    user_score=0, ai_score=0, turn=1,
    user_shots=[], ai_shots=[],
    user_history=[], ai_history=[],
    game_over=False, last_result=None,
    sudden_death=False, ai_mode="Copycat (Markovian)",
    shot_log=[],
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------------------------------------------------------------------------
# AI engines
# ---------------------------------------------------------------------------
def get_ai_move(mode: str, is_kicker: bool, history: list) -> int:
    """Return an action index (0/1/2) for the chosen AI mode."""
    if mode == "Totally Random":
        return random.randint(0, 2)

    if mode == "Pure Statistical":
        # Kicker: pick column with highest row-average success
        # Keeper: pick column with lowest kicker row-average
        if is_kicker:
            return int(np.argmax(np.mean(PAYOFF_MATRIX, axis=1)))
        else:
            return int(np.argmin(np.mean(PAYOFF_MATRIX, axis=0)))

    if mode == "Copycat (Markovian)":
        if not history:
            return random.randint(0, 2)
        last = history[-1]
        return last if not is_kicker else {0: 1, 1: 2, 2: 0}[last]

    if mode == "Balanced":
        if random.random() < 0.25:
            return random.randint(0, 2)
        return get_ai_move("Pure Statistical", is_kicker, history)

    return random.randint(0, 2)

# ---------------------------------------------------------------------------
# Scoreboard helper
# ---------------------------------------------------------------------------
def render_scoreboard():
    pairs = [
        ("YOU", st.session_state.user_shots, st.session_state.user_score),
        ("AI",  st.session_state.ai_shots,   st.session_state.ai_score),
    ]
    for label, shots, score in pairs:
        html = (f'<div style="display:flex;align-items:center;margin-bottom:8px;">'
                f'<div style="width:60px;font-weight:700;font-size:1rem;">{label}</div>')
        for i in range(5):
            if i < len(shots):
                char, cls = ("●", "goal") if shots[i] else ("✕", "miss")
                html += f'<div class="shot-box {cls}">{char}</div>'
            else:
                html += '<div class="shot-box empty"> </div>'
        html += f'<div style="margin-left:14px;font-size:1.5rem;font-weight:700;">{score}</div></div>'
        st.markdown(html, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Winner detection
# ---------------------------------------------------------------------------
def check_winner():
    u, a = st.session_state.user_score, st.session_state.ai_score
    u_rem = 5 - len(st.session_state.user_shots)
    a_rem = 5 - len(st.session_state.ai_shots)
    if not st.session_state.sudden_death:
        if u > a + a_rem:
            return "USER"
        if a > u + u_rem:
            return "AI"
        if st.session_state.turn > 10:
            if u == a:
                st.session_state.sudden_death = True
                return "SUDDEN_DEATH"
            return "USER" if u > a else "AI"
    else:
        if (len(st.session_state.user_shots) == len(st.session_state.ai_shots)
                and u != a):
            return "USER" if u > a else "AI"
    return None

# ---------------------------------------------------------------------------
# Analytics panel  (shown after 4+ completed rounds)
# ---------------------------------------------------------------------------
def render_analytics():
    user_shots = st.session_state.user_shots
    ai_shots   = st.session_state.ai_shots
    user_hist  = st.session_state.user_history

    if len(user_shots) < 2:
        return

    st.divider()
    st.subheader("📊 Live Match Analysis")

    user_rate = sum(user_shots) / len(user_shots) * 100 if user_shots else 0
    ai_rate   = sum(ai_shots)   / len(ai_shots)   * 100 if ai_shots   else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Your conversion",  f"{user_rate:.0f}%")
    c2.metric("AI conversion",    f"{ai_rate:.0f}%")
    c3.metric("Your shots taken", len(user_shots))

    # Shot distribution
    if user_hist:
        left_n   = user_hist.count(0)
        center_n = user_hist.count(1)
        right_n  = user_hist.count(2)
        total    = len(user_hist)
        c4.metric("Shot spread (L/C/R)",
                  f"{left_n}/{center_n}/{right_n}")

    # Pattern warnings
    if user_hist and len(user_hist) >= 3:
        last3 = user_hist[-3:]
        if len(set(last3)) == 1:
            direction = ACTIONS[last3[0]]
            st.warning(
                f"⚠️ You've shot **{direction}** three times in a row — "
                f"the AI is exploiting this pattern!"
            )

    left_pct   = user_hist.count(0) / len(user_hist) * 100 if user_hist else 33
    center_pct = user_hist.count(1) / len(user_hist) * 100 if user_hist else 33
    right_pct  = user_hist.count(2) / len(user_hist) * 100 if user_hist else 33

    if left_pct > 55:
        st.info("💡 You shoot Left a lot — try mixing in more Right shots to stay unpredictable.")
    elif right_pct > 55:
        st.info("💡 You shoot Right a lot — try mixing in more Left shots.")

    # Shot log
    if st.session_state.shot_log:
        with st.expander("📋 Shot-by-shot log"):
            for entry in st.session_state.shot_log:
                st.markdown(entry)

# ---------------------------------------------------------------------------
# Payoff matrix explorer
# ---------------------------------------------------------------------------
def render_matrix_info():
    with st.expander("🔬 Data-Derived Payoff Matrix (hover for sample sizes)"):
        st.markdown(
            "Each cell shows **P(Goal)** from 482 real European penalties. "
            "Cells marked *(sparse)* had fewer than 10 samples and use "
            "direction-level aggregation."
        )
        header = f"| Kicker \\ Keeper | Left | Center | Right |"
        sep    = "|---|---|---|---|"
        rows   = [header, sep]
        for i, kd in enumerate(ACTIONS):
            cells = []
            for j in range(3):
                n   = SAMPLE_COUNTS[i][j]
                val = PAYOFF_MATRIX[i][j]
                note = " *(sparse)*" if n < 10 else ""
                cells.append(f"{val:.2f} (n={n}){note}")
            rows.append(f"| **{kd}** | {cells[0]} | {cells[1]} | {cells[2]} |")
        st.markdown("\n".join(rows))

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------
st.title("⚽ Penalty Shootout AI")
st.caption("A game theory + RL project — built on 482 real European penalty kicks")

# Mode selector (only on first turn)
if st.session_state.turn == 1:
    col_sel, col_info = st.columns([2, 3])
    with col_sel:
        st.session_state.ai_mode = st.selectbox(
            "Choose AI difficulty:",
            ["Totally Random", "Pure Statistical", "Copycat (Markovian)", "Balanced"],
            index=2,
        )
    with col_info:
        mode_desc = {
            "Totally Random":       "Shoots and saves randomly — your warm-up.",
            "Pure Statistical":     "Always picks the highest-probability direction from the data.",
            "Copycat (Markovian)":  "Mimics your last shot. The stateful RL agent was trained to beat this.",
            "Balanced":             "Mix of statistical and random — harder to predict.",
        }
        st.info(mode_desc[st.session_state.ai_mode])
else:
    st.caption(f"Opponent strategy: **{st.session_state.ai_mode}**")

st.divider()

# Scoreboard
render_scoreboard()
if st.session_state.sudden_death:
    st.warning("⚡ SUDDEN DEATH — next score wins!")

winner = check_winner()

# ---------------------------------------------------------------------------
# Game over
# ---------------------------------------------------------------------------
if winner in ("USER", "AI"):
    if winner == "USER":
        st.success("🎉 You win!")
    else:
        st.error("💀 AI wins!")
    render_analytics()
    render_matrix_info()
    if st.button("🔄 Play again"):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ---------------------------------------------------------------------------
# Show last result then wait for Next
# ---------------------------------------------------------------------------
elif st.session_state.last_result:
    res = st.session_state.last_result
    if res["scored"]:
        st.success(res["msg"])
    else:
        st.error(res["msg"])

    render_analytics()
    render_matrix_info()

    if st.button("Next penalty ➡️"):
        st.session_state.last_result = None
        st.rerun()

# ---------------------------------------------------------------------------
# Active penalty
# ---------------------------------------------------------------------------
else:
    is_kicking = st.session_state.turn % 2 != 0
    if is_kicking:
        st.subheader("🎯 Your turn to KICK")
        st.write("Pick a direction:")
    else:
        st.subheader("🧤 Your turn to SAVE")
        st.write("Guess where the AI will shoot:")

    cols = st.columns(3)
    choice = None
    if cols[0].button("⬅️ LEFT",   use_container_width=True): choice = 0
    if cols[1].button("⬆️ CENTER", use_container_width=True): choice = 1
    if cols[2].button("➡️ RIGHT",  use_container_width=True): choice = 2

    if choice is not None:
        if is_kicking:
            ai_dive = get_ai_move(st.session_state.ai_mode, False, st.session_state.user_history)
            p_goal  = PAYOFF_MATRIX[choice][ai_dive]
            scored  = random.random() < p_goal
            st.session_state.user_shots.append(1 if scored else 0)
            if scored:
                st.session_state.user_score += 1

            matched = (choice == ai_dive)
            if scored:
                detail = (f"Keeper dived **{ACTIONS[ai_dive]}** — went the wrong way! ✅"
                          if not matched else
                          f"Keeper dived **{ACTIONS[ai_dive]}** — same direction, but you found the corner!")
                msg = f"⚽ GOAL! You shot **{ACTIONS[choice]}**. {detail} (P(goal)={p_goal:.0%}, n={SAMPLE_COUNTS[choice][ai_dive]})"
            else:
                detail = (f"Keeper dived **{ACTIONS[ai_dive]}** — guessed right and blocked it! ❌"
                          if matched else
                          f"Keeper dived **{ACTIONS[ai_dive]}** — wrong way, but you still missed! Unlucky ({p_goal:.0%} chance of scoring).")
                msg = f"🧤 Missed! You shot **{ACTIONS[choice]}**. {detail} (P(goal)={p_goal:.0%}, n={SAMPLE_COUNTS[choice][ai_dive]})"

            log_entry = f"Round {st.session_state.turn//2 + 1} | You kick {ACTIONS[choice]} vs keeper {ACTIONS[ai_dive]} → {'GOAL' if scored else 'MISSED'} (p={p_goal:.2f})"
        else:
            ai_shot = get_ai_move(st.session_state.ai_mode, True, st.session_state.user_history)
            p_goal  = PAYOFF_MATRIX[ai_shot][choice]
            scored  = random.random() < p_goal
            st.session_state.ai_shots.append(1 if scored else 0)
            if scored:
                st.session_state.ai_score += 1

            matched = (ai_shot == choice)
            if scored:
                detail = (f"You dived **{ACTIONS[choice]}** — went the wrong way! ❌"
                          if not matched else
                          f"You dived **{ACTIONS[choice]}** — right direction, but AI found the corner!")
                msg = f"⚽ AI scored! AI shot **{ACTIONS[ai_shot]}**. {detail} (P(goal)={p_goal:.0%}, n={SAMPLE_COUNTS[ai_shot][choice]})"
            else:
                detail = (f"You dived **{ACTIONS[choice]}** — great read, blocked it! ✅"
                          if matched else
                          f"You dived **{ACTIONS[choice]}** — wrong way, but AI still missed! Lucky ({p_goal:.0%} chance of scoring).")
                msg = f"🎉 Saved! AI shot **{ACTIONS[ai_shot]}**. {detail} (P(goal)={p_goal:.0%}, n={SAMPLE_COUNTS[ai_shot][choice]})"

            log_entry = f"Round {st.session_state.turn//2 + 1} | AI kicks {ACTIONS[ai_shot]} vs you dive {ACTIONS[choice]} → {'GOAL' if scored else 'SAVED'} (p={p_goal:.2f})"

        st.session_state.user_history.append(choice)
        st.session_state.shot_log.append(log_entry)
        st.session_state.last_result = {"scored": scored, "msg": msg}
        st.session_state.turn += 1
        st.rerun()
