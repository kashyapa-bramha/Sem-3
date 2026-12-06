"""Generates the report diagrams (PNG) into docs/diagrams/. Usage: python scripts/make_diagrams.py"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
COLORS = {"ui": "#dbeafe", "core": "#fde68a", "nlu": "#dcfce7", "data": "#fecaca", "tool": "#e9d5ff", "ext": "#e5e7eb"}


def canvas(w: float, h: float, title: str):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    return fig, ax


def box(ax, x, y, w, h, text, kind="core", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc=COLORS[kind], ec="#374151", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    return (x, y, w, h)


def edge(b, side):
    x, y, w, h = b
    return {"l": (x, y + h / 2), "r": (x + w, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[side]


def arrow(ax, p, q, label=None, both=False, rad=0.0, fs=8, lp=None):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="<->" if both else "->", lw=1.3, color="#111827",
                                                    connectionstyle=f"arc3,rad={rad}"))
    if label:
        x, y = lp if lp else ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12)
        ax.text(x, y, label, ha="center", fontsize=fs, color="#374151", bbox=dict(fc="white", ec="none", pad=0.5))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = canvas(14, 7, "Figure 1. High-level architecture")
    user = box(ax, 0.2, 3, 1.3, 1, "User", "ui")
    ui = box(ax, 1.9, 3, 1.9, 1, "Web chat UI\nCLI / JSON API", "ui")
    app = box(ax, 4.2, 3, 1.9, 1, "Flask app\nvalidation,\nsession id", "ui")
    dm = box(ax, 6.6, 3, 2.1, 1, "Dialogue manager\nslots, confirmation,\ncontext", "core")
    nlu = box(ax, 6.6, 5.3, 2.1, 1, "NLU\nintent + entities", "nlu")
    st = box(ax, 6.6, 0.7, 2.1, 1, "State store\n(sessions table\nin SQLite)", "data")
    tb = box(ax, 9.3, 3, 1.9, 1, "Tool layer\nbook / apply /\ncancel / check", "tool")
    rl = box(ax, 9.3, 5.3, 1.9, 1, "Rule engine\n(pure functions)", "tool")
    reg = box(ax, 11.8, 0.7, 1.9, 1, "Permit registry\n(simulated, can\nbe offline)", "ext")
    db = box(ax, 11.8, 3, 1.9, 1, "SQLite\nlocations, permits,\nbookings, audit", "data")
    for a, b in ((user, ui), (ui, app), (app, dm)):
        arrow(ax, edge(a, "r"), edge(b, "l"), both=True)
    arrow(ax, edge(dm, "t"), edge(nlu, "b"), both=True)
    arrow(ax, edge(dm, "b"), edge(st, "t"), both=True)
    arrow(ax, edge(dm, "r"), edge(tb, "l"))
    arrow(ax, edge(tb, "t"), edge(rl, "b"))
    arrow(ax, edge(tb, "b"), edge(reg, "l"), rad=0.25)
    arrow(ax, edge(tb, "r"), edge(db, "l"), both=True)
    arrow(ax, edge(reg, "t"), edge(db, "b"))
    save(fig, "fig1_architecture.png")


def pipeline():
    fig, ax = canvas(14, 5.2, "Figure 2. User-to-response pipeline")
    top = [("1 Validate input", "app.py\ndialogue._validate", "ui"), ("2 Normalise", "nlu.normalise", "nlu"),
           ("3 Load state", "state.StateStore", "data"), ("4 Intent +\nentities", "nlu.NLU.parse", "nlu"),
           ("5 Interpret vs\nawaiting slot", "dialogue._dispatch", "core")]
    bottom = [("6 Update context,\nask if missing", "dialogue._apply\n_ask", "core"), ("7 Tool call:\nrules + registry", "tools.py\nrules.py", "tool"),
              ("8 Confirm, then\nexecute", "tools.book /\napply / cancel", "tool"), ("9 Status-tagged\nreply", "responses.py", "core"),
              ("10 Save state", "state.StateStore", "data")]
    prev = None
    for i, (t, sub, kind) in enumerate(top):
        b = box(ax, 0.3 + i * 2.75, 3.3, 2.3, 1.2, t, kind)
        ax.text(0.3 + i * 2.75 + 1.15, 3.1, sub, ha="center", va="top", fontsize=7, color="#374151")
        if prev:
            arrow(ax, edge(prev, "r"), edge(b, "l"))
        prev = b
    first_bottom = None
    for i, (t, sub, kind) in enumerate(bottom):
        b = box(ax, 0.3 + i * 2.75, 0.6, 2.3, 1.2, t, kind)
        ax.text(0.3 + i * 2.75 + 1.15, 0.4, sub, ha="center", va="top", fontsize=7, color="#374151")
        if first_bottom is None:
            first_bottom = b
            arrow(ax, edge(prev, "b"), edge(b, "t"), rad=0.0)
        else:
            arrow(ax, edge(prev2, "r"), edge(b, "l"))
        prev2 = b
    ax.text(7, 2.35, "slot missing or ambiguous: reply with a question after step 6 and save state (step 10)",
            ha="center", fontsize=8, style="italic", color="#92400e")
    save(fig, "fig2_pipeline.png")


def state_machine():
    fig, ax = canvas(12, 6, "Figure 3. Dialogue control states")
    idle = box(ax, 0.5, 2.4, 2, 1.1, "Idle", "core", 11)
    slot = box(ax, 4.2, 4.4, 2.6, 1.1, "AwaitingSlot\n(date, crew, production ...)", "nlu")
    choice = box(ax, 4.2, 0.4, 2.6, 1.1, "AwaitingChoice\n(ambiguous location)", "nlu")
    conf = box(ax, 8.8, 2.4, 2.6, 1.1, "AwaitingConfirmation", "tool")
    arrow(ax, (0.8, 3.5), (4.2, 5.1), "slot missing", lp=(1.9, 4.6))
    arrow(ax, (5.0, 4.4), (2.2, 3.5), "query answered", rad=-0.1, lp=(4.0, 3.8))
    arrow(ax, (0.8, 2.4), (4.2, 0.8), "ambiguous", lp=(1.5, 1.2))
    arrow(ax, (4.2, 1.3), (2.2, 2.4), "unresolved: re-ask", lp=(3.9, 2.0))
    arrow(ax, (5.5, 1.5), (5.5, 4.4), "chosen", rad=0.35, lp=(6.4, 3.0))
    arrow(ax, (6.8, 4.9), (9.1, 3.5), "all slots valid")
    arrow(ax, (8.8, 2.8), (2.5, 2.8), "yes -> execute (tagged)\nno -> nothing changed", rad=0.0, lp=(7.6, 3.0))
    ax.text(5.5, 5.8, "invalid reply: re-ask and clear the old value", ha="center", fontsize=8, style="italic")
    ax.text(10.1, 1.7, "changed detail: re-validate,\nnew summary", ha="center", fontsize=8, style="italic")
    save(fig, "fig3_dialogue_states.png")


def er_diagram():
    fig, ax = canvas(14, 8, "Figure 4. Data model (SQLite)")
    tables = {
        "productions": (0.4, 3.4, ["id PK", "title (unique)"]),
        "locations": (9.8, 3.1, ["id PK", "name, type, area", "max_crew", "night_allowed, drone_allowed", "required_permits (json)", "blackout_dates (json)"]),
        "permits": (4.95, 4.6, ["id PK", "production_id FK", "location_id FK", "permit_type", "status: APPROVED|PENDING|REJECTED", "valid_from, valid_to", "reference_no"]),
        "bookings": (4.95, 0.7, ["id PK", "production_id FK", "location_id FK", "shoot_date, crew_size", "night, drone, pyro", "status: CONFIRMED|CANCELLATION_REQUESTED|CANCELLED", "UNIQUE(location, date) when active"]),
        "sessions": (0.4, 0.5, ["session_id PK", "state_json", "updated_at"]),
        "audit_log": (0.4, 5.5, ["id PK", "ts, session_id", "action", "status", "detail (json)"]),
    }
    boxes = {}
    for name, (x, y, cols) in tables.items():
        h = 0.45 + 0.32 * len(cols)
        w = 4.6 if name == "bookings" else (4.1 if name == "permits" else 3.4)
        box(ax, x, y, w, h, "", "data")
        ax.text(x + 0.1, y + h - 0.2, name, fontweight="bold", fontsize=9, va="center")
        for i, c in enumerate(cols):
            ax.text(x + 0.15, y + h - 0.6 - i * 0.32, c, fontsize=7.5, va="center")
        boxes[name] = (x, y, w, h)
    arrow(ax, (3.8, 4.2), (4.95, 5.7), "1..n", lp=(4.0, 5.2))
    arrow(ax, (2.1, 3.4), (4.95, 2.0), "1..n", lp=(3.2, 2.5))
    arrow(ax, (9.8, 4.6), (9.05, 5.7), "1..n", lp=(9.8, 5.3))
    arrow(ax, (10.5, 3.1), (9.55, 2.0), "1..n", lp=(10.3, 2.5))
    save(fig, "fig4_data_model.png")


def main():
    architecture()
    pipeline()
    state_machine()
    er_diagram()
    print(f"diagrams written to {OUT}")


if __name__ == "__main__":
    main()
