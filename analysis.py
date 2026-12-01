"""Gym member segments: who should get the monthly $10 extras credit?

Run:  .venv/bin/python analysis.py
Every number on the slides comes from this script. Outputs go to outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
TEST_SHARE = 0.30
K_RANGE = range(1, 9)
CHOSEN_K = 4  # picked from the elbow, see outputs/elbow_train_vs_test.png

# Features: how a member uses the gym and who they are.
# Left out: member_id (just a label, says nothing about the member).
FEATURES = [
    "age",
    "visits_per_month",
    "avg_visit_minutes",
    "classes_per_month",
    "months_member",
    "monthly_extras_spend",
]

# Finance's assumptions
CREDIT_COST = 10  # $ per member per month
SPEND_CUTOFF = 20  # members spending $20+ would spend the same anyway
EXTRA_SPEND_IF_CREDIT = 25  # members under $20 spend $25 more with the credit
MARGIN = 0.60  # 60% margin on extras

# Segment names, in order Group 1..4 (groups are numbered from lowest to highest
# average extras spend). Replace with your own names and rerun.
SEGMENT_NAMES = {1: "Group 1", 2: "Group 2", 3: "Group 3", 4: "Group 4"}

NEW_MEMBER = {
    "age": 30,
    "visits_per_month": 4,
    "avg_visit_minutes": 42,
    "classes_per_month": 1,
    "months_member": 5,
    "monthly_extras_spend": 10,
}

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

INK, MUTED, GRID, ACCENT = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})

lines = []


def say(text=""):
    print(text)
    lines.append(str(text))


# ---------------------------------------------------------------- 1. split
members = pd.read_csv(HERE / "data" / "gym_members.csv")
train, test = train_test_split(members, test_size=TEST_SHARE, random_state=SEED)
say(f"Members: {len(members)}  train: {len(train)}  test: {len(test)}")
say(f"Average extras spend (all members): ${members.monthly_extras_spend.mean():.2f}")

# Scaling is fitted on training members only, then applied to test members.
scaler = StandardScaler().fit(train[FEATURES])
X_train = scaler.transform(train[FEATURES])
X_test = scaler.transform(test[FEATURES])


def spread(X, centers):
    """Sum of squared distances from each member to its nearest center."""
    d2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return d2.min(axis=1).sum()


# ------------------------------------------- 2-3. fit k = 1..8, train vs test
models, rows = {}, []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X_train)
    models[k] = km
    rows.append(
        {
            "k": k,
            "train_spread": round(km.inertia_, 1),
            "test_spread": round(spread(X_test, km.cluster_centers_), 1),
        }
    )
elbow = pd.DataFrame(rows)
elbow.to_csv(OUT / "elbow_train_vs_test.csv", index=False)
say("\nWithin-group spread (sum of squared distances, scaled features)")
say(elbow.to_string(index=False))

base_test = elbow.loc[elbow.k == 1, "test_spread"].item()
v1_test = elbow.loc[elbow.k == CHOSEN_K, "test_spread"].item()
say(
    f"\nTest members: spread at k=1 (baseline) {base_test:.1f}, at k={CHOSEN_K} (v1) "
    f"{v1_test:.1f}, a {1 - v1_test / base_test:.0%} drop"
)

# -------------------------------------------- v1: name the groups consistently
km = models[CHOSEN_K]
centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=FEATURES)
# Number groups 1..k from lowest to highest average extras spend so the order
# never depends on k-means' random label numbers.
order = centers.monthly_extras_spend.sort_values().index.tolist()
label_to_group = {label: i + 1 for i, label in enumerate(order)}


def segment_of(rows_df):
    X = scaler.transform(rows_df[FEATURES])
    return np.array([label_to_group[label] for label in km.predict(X)])


def credit_net(spend):
    """Gym's monthly net from giving one member the $10 credit."""
    if spend >= SPEND_CUTOFF:
        return -CREDIT_COST
    return EXTRA_SPEND_IF_CREDIT * MARGIN - CREDIT_COST  # +$5


members["segment"] = segment_of(members)
members["credit_net"] = members.monthly_extras_spend.apply(credit_net)
train = train.assign(segment=segment_of(train))
train["credit_net"] = train.monthly_extras_spend.apply(credit_net)

# Decide per segment from the training members: give the credit where it nets > $0.
train_net = train.groupby("segment").credit_net.sum()
CREDIT_SEGMENTS = sorted(s for s, net in train_net.items() if net > 0)

profile = (
    members.groupby("segment")[FEATURES]
    .mean()
    .round(1)
    .assign(
        members=members.groupby("segment").size(),
        share_under_20=members.groupby("segment")
        .monthly_extras_spend.apply(lambda s: (s < SPEND_CUTOFF).mean())
        .round(2),
        credit_net_all=members.groupby("segment").credit_net.sum(),
        gets_credit=lambda df: df.index.isin(CREDIT_SEGMENTS),
    )
)
profile.insert(0, "name", [SEGMENT_NAMES[s] for s in profile.index])
profile.to_csv(OUT / "segment_profiles.csv")
centers_named = centers.loc[order].round(1).reset_index(drop=True)
centers_named.index = [SEGMENT_NAMES[i + 1] for i in range(CHOSEN_K)]
centers_named.to_csv(OUT / "segment_centers_train.csv")

say(f"\nGroup centers (average training member per group, original units)")
say(centers_named.to_string())
say(f"\nAll 330 members by segment")
say(profile.to_string())
say(f"\nTraining-member net per segment if credited: {train_net.to_dict()}")
say(f"Segments that get the credit: {[SEGMENT_NAMES[s] for s in CREDIT_SEGMENTS]}")


# ------------------------------------------------------------ 4. the decision
def credit_rule(member):
    """Take one member's features; return (segment name, gets the $10 credit?)."""
    seg = segment_of(pd.DataFrame([member]))[0]
    return SEGMENT_NAMES[seg], bool(seg in CREDIT_SEGMENTS)


seg_name, gets = credit_rule(NEW_MEMBER)
say(f"\nNew member {NEW_MEMBER}")
say(f"  -> segment: {seg_name}, gets credit: {'yes' if gets else 'no'}")

# ------------------------------------------------------------- 5. the value
baseline_net = members.credit_net.sum()
v1_net = members.loc[members.segment.isin(CREDIT_SEGMENTS), "credit_net"].sum()
credited_v1 = members.segment.isin(CREDIT_SEGMENTS).sum()
value = pd.DataFrame(
    [
        {
            "plan": "Baseline: credit to everyone",
            "members_credited": len(members),
            "credit_cost": len(members) * CREDIT_COST,
            "monthly_net": baseline_net,
        },
        {
            "plan": "v1: credit to chosen segments",
            "members_credited": credited_v1,
            "credit_cost": credited_v1 * CREDIT_COST,
            "monthly_net": v1_net,
        },
    ]
)
value.to_csv(OUT / "credit_value_baseline_vs_v1.csv", index=False)
say("\nMonthly net from the $10 credit, member by member (all 330 members)")
say(value.to_string(index=False))
say(f"Difference: ${v1_net - baseline_net:+,.0f} a month")

(OUT / "analysis_output.txt").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ charts
def dollars(v):
    return f"{'−' if v < 0 else '+' if v > 0 else ''}${abs(v):,.0f}"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# Elbow: training and test side by side, each on its own scale (test has fewer members).
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
for ax, col, title in (
    (axes[0], "train_spread", f"Training members ({len(train)})"),
    (axes[1], "test_spread", f"Test members ({len(test)}), same centers"),
):
    ax.plot(elbow.k, elbow[col], color=MUTED, linewidth=2, marker="o", markersize=7)
    chosen = elbow.loc[elbow.k == CHOSEN_K, col].item()
    ax.plot([CHOSEN_K], [chosen], marker="o", markersize=11, color=ACCENT, zorder=3)
    ax.annotate(
        f"k = {CHOSEN_K}",
        (CHOSEN_K, chosen),
        xytext=(12, 14),
        textcoords="offset points",
        color=ACCENT,
        fontweight="bold",
    )
    ax.set_title(title, loc="left", color=INK, fontsize=12)
    ax.set_xlabel("Number of groups (k)", color=MUTED)
    ax.set_xticks(list(K_RANGE))
    ax.set_ylim(0, elbow[col].max() * 1.08)
    style(ax)
axes[0].set_ylabel("Within-group spread", color=MUTED)
fig.tight_layout()
fig.savefig(OUT / "elbow_train_vs_test.png", dpi=200)
plt.close(fig)

# Monthly net: baseline vs v1
fig, ax = plt.subplots(figsize=(6.4, 4.2))
nets = [baseline_net, v1_net]
bars = ax.bar(
    ["Baseline\n(credit to everyone)", "v1\n(credit to chosen segments)"],
    nets,
    color=[MUTED, ACCENT],
    width=0.55,
)
for bar, v in zip(bars, nets):
    ax.annotate(
        dollars(v),
        (bar.get_x() + bar.get_width() / 2, v),
        xytext=(0, 6 if v >= 0 else -18),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
        fontsize=13,
        color=INK,
    )
ax.axhline(0, color=INK, linewidth=1)
ax.set_ylabel("Gym's monthly net from the $10 credit", color=MUTED)
lo, hi = min(nets + [0]), max(nets + [0])
pad = (hi - lo) * 0.18
ax.set_ylim(lo - pad, hi + pad)
ax.yaxis.set_major_formatter(
    matplotlib.ticker.FuncFormatter(
        lambda v, _: "$0" if v == 0 else f"{'−' if v < 0 else ''}${abs(v):,.0f}"
    )
)
style(ax)
fig.tight_layout()
fig.savefig(OUT / "credit_net_baseline_vs_v1.png", dpi=200)
plt.close(fig)


# ------------------------------------------------------------ table images
def table_image(header, rows, path, bold_last=False, col_widths=None, height=None):
    fig, ax = plt.subplots(figsize=(9, height or 0.5 + 0.45 * (len(rows) + 1)))
    ax.axis("off")
    t = ax.table(
        cellText=rows,
        colLabels=header,
        cellLoc="left",
        colLoc="left",
        loc="center",
        edges="horizontal",
        colWidths=col_widths,
    )
    t.auto_set_font_size(False)
    t.set_fontsize(13)
    t.scale(1, 2.1)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_text_props(color=MUTED)
        if bold_last and r == len(rows):
            cell.set_text_props(fontweight="bold")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


table_image(
    ["Test members (never seen)", "k = 1 (baseline)", f"k = {CHOSEN_K} (v1)"],
    [["Within-group spread", f"{base_test:.0f}", f"{v1_test:.0f}"],
     ["Drop vs baseline", "", f"{1 - v1_test / base_test:.0%}"]],
    OUT / "table_test_spread.png",
    col_widths=[0.42, 0.29, 0.29],
)

seg_cols = [SEGMENT_NAMES[s] for s in profile.index]
p = profile
table_image(
    [""] + seg_cols,
    [
        ["Members"] + [f"{n}" for n in p.members],
        ["Age"] + [f"{v:.0f}" for v in p.age],
        ["Visits / month"] + [f"{v:.0f}" for v in p.visits_per_month],
        ["Classes / month"] + [f"{v:.0f}" for v in p.classes_per_month],
        ["Months a member"] + [f"{v:.0f}" for v in p.months_member],
        ["Extras spend / month"] + [f"${v:.0f}" for v in p.monthly_extras_spend],
        ["Gets $10 credit"] + ["Yes" if g else "No" for g in p.gets_credit],
        ["New member"] + ["◀ here" if s == seg_name else "" for s in seg_cols],
    ],
    OUT / "table_segments.png",
    col_widths=[0.34] + [0.66 / CHOSEN_K] * CHOSEN_K,
)

table_image(
    ["Each month, all 330 members", "Credited", "Cost", "Net to gym"],
    [
        ["Baseline: credit to everyone", f"{len(members)}",
         f"${len(members) * CREDIT_COST:,}", dollars(baseline_net)],
        ["v1: credit to chosen segments", f"{credited_v1}",
         f"${credited_v1 * CREDIT_COST:,}", dollars(v1_net)],
        ["Difference", "", "", dollars(v1_net - baseline_net)],
    ],
    OUT / "table_credit_value.png",
    bold_last=True,
    col_widths=[0.46, 0.16, 0.16, 0.22],
)
