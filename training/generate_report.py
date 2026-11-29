from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from classes.grid.Map import DB_Maps

PALETTE = {
    "PPO": "#1f4e78",
    "DQN": "#d95f02",
    "Baseline": "#666666",
    "Draw": "#b3b3b3",
}

PHASE_ORDER = [
    "fase1_map1_baseline",
    "fase2_map2_baseline",
    "fase3_map3_baseline",
    "fase4_allmaps_baseline",
    "fase5_tactical",
    "fase6_aggressive",
    "fase7_multiprofile",
]

PHASE_SHORT_LABELS = {
    "fase1_map1_baseline": "F1: Mappa 1",
    "fase2_map2_baseline": "F2: Mappe 1–2",
    "fase3_map3_baseline": "F3: Mappe 1–3",
    "fase4_allmaps_baseline": "F4: Tutte",
    "fase5_tactical": "F5: Tutte\n(Tact)",
    "fase6_aggressive": "F6: Tutte\n(Aggr)",
    "fase7_multiprofile": "F7: Tutte\n(Multi)",
}

DIFFICULTY_ORDER = ["easy", "medium", "hard"]
DIFFICULTY_LABELS = {
    "easy": "Easy (T=3.0)",
    "medium": "Medium (T=1.0)",
    "hard": "Hard (T=0.3)",
}


def setup_matplotlib_style():
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 300,
        }
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows]) + "\n"


def _df_to_latex_fallback(df: pd.DataFrame, caption: str, label: str) -> str:
    col_spec = "l" + "c" * (len(df.columns) - 1)
    def escape(value):
        return str(value).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")

    header = " & ".join(escape(c) for c in df.columns) + r" \\"
    body = "\n".join(
        " & ".join(escape(v) for v in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    )
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        "\\hline\n"
        f"{header}\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def save_table(df: pd.DataFrame, out_dir: Path, stem: str, caption: str, label: str):
    md_path = out_dir / f"{stem}.md"
    tex_path = out_dir / f"{stem}.tex"

    md_path.write_text(_df_to_markdown(df), encoding="utf-8")
    try:
        tex_code = df.to_latex(index=False, escape=True, caption=caption, label=label)
    except ImportError:
        tex_code = _df_to_latex_fallback(df, caption, label)
    tex_path.write_text(tex_code, encoding="utf-8")


def build_tables_for_size(
    grid_size: int,
    eval_df: pd.DataFrame,
    time_df: pd.DataFrame,
    tables_dir: Path,
):
    rl_eval = eval_df[eval_df["algorithm"].isin(["PPO", "DQN"])].copy()
    per_seed_phase = (
        rl_eval.groupby(["algorithm", "phase", "train_seed"], as_index=False)
        .agg(
            win_rate=("win", lambda s: s.mean() * 100.0),
            reward_mean=("ep_reward", "mean"),
            turns_mean=("turns", "mean"),
        )
        .merge(
            time_df[["algorithm", "phase", "seed", "seconds"]],
            left_on=["algorithm", "phase", "train_seed"],
            right_on=["algorithm", "phase", "seed"],
            how="left",
        )
    )

    t1 = (
        per_seed_phase.groupby(["algorithm", "phase"], as_index=False)
        .agg(
            wr_m=("win_rate", "mean"),
            wr_s=("win_rate", "std"),
            rew_m=("reward_mean", "mean"),
            rew_s=("reward_mean", "std"),
            trn_m=("turns_mean", "mean"),
            sec_m=("seconds", "mean"),
        )
        .fillna(0.0)
    )
    order_map = {name: i for i, name in enumerate(PHASE_ORDER)}
    t1["_ord"] = t1["phase"].map(order_map).fillna(99)
    t1 = t1.sort_values(["algorithm", "_ord"])

    t1_fmt = pd.DataFrame(
        {
            "Algoritmo": t1["algorithm"],
            "Fase Curriculum": t1["phase"],
            "Win Rate (%)": t1.apply(lambda r: f"{r['wr_m']:.1f} ± {r['wr_s']:.1f}", axis=1),
            "Reward Medio": t1.apply(lambda r: f"{r['rew_m']:.2f} ± {r['rew_s']:.2f}", axis=1),
            "Turni Medi": t1["trn_m"].map(lambda x: f"{x:.2f}"),
            "Tempo Train (s)": t1["sec_m"].map(lambda x: f"{x:.1f}"),
        }
    )
    save_table(
        t1_fmt,
        tables_dir,
        "tabella_1_curriculum",
        f"Progressione delle 7 fasi del Curriculum Learning su griglia {grid_size}x{grid_size}.",
        f"tab:curriculum_sz{grid_size}",
    )

    final_eval = eval_df[eval_df["phase"].isin(["fase7_multiprofile", "heuristic"])].copy()
    by_map_seed = (
        final_eval.groupby(["algorithm", "map_id", "train_seed"], as_index=False)
        .agg(win_rate=("win", lambda s: s.mean() * 100.0), turns=("turns", "mean"))
    )
    by_map = (
        by_map_seed.groupby(["algorithm", "map_id"], as_index=False)
        .agg(wr_m=("win_rate", "mean"), wr_s=("win_rate", "std"), trn_m=("turns", "mean"))
        .fillna(0.0)
    )

    overall_seed = (
        final_eval.groupby(["algorithm", "train_seed"], as_index=False)
        .agg(win_rate=("win", lambda s: s.mean() * 100.0), turns=("turns", "mean"))
    )
    overall = (
        overall_seed.groupby(["algorithm"], as_index=False)
        .agg(wr_m=("win_rate", "mean"), wr_s=("win_rate", "std"), trn_m=("turns", "mean"))
        .fillna(0.0)
    )

    t2_rows = []
    for algo in ["Baseline", "PPO", "DQN"]:
        sub = by_map[by_map["algorithm"] == algo]
        ov_df = overall[overall["algorithm"] == algo]
        if ov_df.empty:
            continue
        ov = ov_df.iloc[0]
        row = {"Modello": algo}
        for m_id in [1, 2, 3]:
            m_row = sub[sub["map_id"] == m_id]
            if not m_row.empty:
                r = m_row.iloc[0]
                row[f"Mappa {m_id} WR (%)"] = f"{r['wr_m']:.1f} ± {r['wr_s']:.1f}"
            else:
                row[f"Mappa {m_id} WR (%)"] = "—"
        row["Totale WR (%)"] = f"{ov['wr_m']:.1f} ± {ov['wr_s']:.1f}"
        row["Turni Medi"] = f"{ov['trn_m']:.2f}"
        t2_rows.append(row)

    t2_fmt = pd.DataFrame(t2_rows)
    save_table(
        t2_fmt,
        tables_dir,
        "tabella_2_vs_baseline",
        f"Confronto deterministico contro la Baseline Euristica sulle tre mappe ({grid_size}x{grid_size}).",
        f"tab:vs_baseline_sz{grid_size}",
    )


def build_arena_tables(grid_size, arena_df, tables_dir):
    if not arena_df.empty:
        t3_rows = []
        for side_label, side_key in [
            ("Lato A (PPO = Ally vs DQN = Enemy)", "PPO_ally_vs_DQN_enemy"),
            ("Lato B (DQN = Ally vs PPO = Enemy)", "DQN_ally_vs_PPO_enemy"),
            ("Totale Bilanciato (Side-Swapping)", None),
        ]:
            sub = (
                arena_df
                if side_key is None
                else arena_df[arena_df["side_config"] == side_key]
            )
            seed_stats = []
            for _, g in sub.groupby("train_seed"):
                seed_stats.append(
                    {
                        "ppo": (g["outcome"] == "PPO").mean() * 100.0,
                        "dqn": (g["outcome"] == "DQN").mean() * 100.0,
                        "draw": (g["outcome"] == "Draw").mean() * 100.0,
                        "turns": g["turns"].mean(),
                    }
                )
            per_s = pd.DataFrame(seed_stats)
            ppo_std = per_s["ppo"].std(ddof=1) if len(per_s) > 1 else 0.0
            dqn_std = per_s["dqn"].std(ddof=1) if len(per_s) > 1 else 0.0
            t3_rows.append(
                {
                    "Configurazione Arena": side_label,
                    "Vittorie PPO (%)": f"{per_s['ppo'].mean():.1f} ± {ppo_std:.1f}",
                    "Vittorie DQN (%)": f"{per_s['dqn'].mean():.1f} ± {dqn_std:.1f}",
                    "Pareggi (%)": f"{per_s['draw'].mean():.1f}",
                    "Durata Media (Turni)": f"{per_s['turns'].mean():.2f}",
                }
            )
        t3_fmt = pd.DataFrame(t3_rows)
        save_table(
            t3_fmt,
            tables_dir,
            "tabella_3_arena",
            f"Esiti dello scontro diretto in Arena tra PPO e DQN con side-swapping ({grid_size}x{grid_size}).",
            f"tab:arena_sz{grid_size}",
        )

    engagement = _arena_engagement_table(arena_df)
    if not engagement.empty:
        save_table(
            engagement, tables_dir, "tabella_3_ingaggio_arena",
            f"Ingaggio in arena ({grid_size}x{grid_size}). Primo attacco mediano nelle partite con attacchi.",
            f"tab:arena_engagement_sz{grid_size}",
        )


def _arena_engagement_table(arena_df):
    columns = ["ally_attacks", "enemy_attacks", "first_attack_turn", "turn_limit_reached"]
    if not set(columns).issubset(arena_df.columns):
        return pd.DataFrame()

    # Exclude legacy arena rows that lack attack/turn-limit columns
    measured = arena_df.dropna(subset=["ally_attacks", "enemy_attacks", "turn_limit_reached"])
    rows = []
    for label, key in (
        ("PPO Ally", "PPO_ally_vs_DQN_enemy"),
        ("DQN Ally", "DQN_ally_vs_PPO_enemy"),
        ("Totale", None),
    ):
        matches = measured if key is None else measured[measured["side_config"].eq(key)]
        if matches.empty:
            continue
        draws = matches["outcome"].eq("Draw")
        engaged = matches["ally_attacks"].add(matches["enemy_attacks"]).gt(0)
        first_attack = matches.loc[engaged, "first_attack_turn"].median() if engaged.any() else np.nan
        row = {
            "Configurazione": label,
            "Partite": len(matches),
            "Pareggi senza att.": int((draws & ~engaged).sum()),
            "Pareggi con att.": int((draws & engaged).sum()),
            "Con att. al limite": int((draws & engaged & matches["turn_limit_reached"].eq(1)).sum()),
            "1° att. (turno)": f"{first_attack:g}" if pd.notna(first_attack) else "—",
            "Att. medi Ally": f"{matches['ally_attacks'].mean():.1f}",
            "Att. medi Enemy": f"{matches['enemy_attacks'].mean():.1f}",
        }
        if "last_attack_turn" in measured:
            eligible = matches.loc[
                draws & engaged & matches["turn_limit_reached"].eq(1)
                & matches["turns"].ge(10) & matches["last_attack_turn"].notna()
            ]
            stalled = eligible["last_attack_turn"].le(eligible["turns"] - 10).sum()
            row["Senza att. negli ultimi 10"] = f"{stalled}/{len(eligible)}" if len(eligible) else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def _format_seed_stats(means, stds):
    return [
        f"{mean:.1f} ± {std:.1f}" if pd.notna(std)
        else f"{mean:.1f}" if pd.notna(mean) else "—"
        for mean, std in zip(means, stds)
    ]


def _opportunity_rates_by_seed(profile_df, per_seed_keys):
    rates = {}
    for action in ("attack", "heal"):
        opportunities = f"{action}_opportunities"
        rate = f"{action}_when_possible_pct"
        if opportunities not in profile_df or rate not in profile_df:
            continue
        # Reconstruct selected counts when older CSVs only stored rounded per-episode rates
        available = profile_df[opportunities]
        reconstructed = (profile_df[rate] * available / 100).round().mask(available.eq(0), 0)
        selected = profile_df.get(f"{action}_actions", reconstructed).fillna(reconstructed)
        counts = (
            profile_df[per_seed_keys].assign(available=available, selected=selected)
            .groupby(per_seed_keys)[["available", "selected"]].sum()
        )
        rates[rate] = 100 * counts["selected"] / counts["available"].where(counts["available"].gt(0))
    return pd.DataFrame(rates)


def _profile_table(profile_df):
    by_class = "job" in profile_df
    keys = ["algorithm", "profile"]
    if by_class:
        keys.append("job")
    per_seed_keys = [*keys, "train_seed"]
    metrics = {
        "attack_pct": "Attacchi (%)",
        "heal_pct": "Cure (%)",
        "fort_pct": "Forti (%)",
    }
    if "win" in profile_df and "assigned_units" not in profile_df:
        profile_df = profile_df.assign(win_pct=100 * profile_df["win"])
        metrics = {"win_pct": "Win Rate (%)", "turns": "Turni medi", **metrics}
    per_seed = profile_df.groupby(per_seed_keys)[list(metrics)].mean()
    rates = _opportunity_rates_by_seed(profile_df, per_seed_keys)
    if not rates.empty:
        per_seed = per_seed.join(rates)
        for rate, label in (
            ("attack_when_possible_pct", "Att. se poss. (%)"),
            ("heal_when_possible_pct", "Cure se poss. (%)"),
        ):
            if rate in rates:
                metrics[rate] = label

    summary = per_seed.groupby(level=keys).agg(["mean", "std"])
    table = summary.index.to_frame(index=False).rename(
        columns={"algorithm": "Algoritmo", "profile": "Profilo", "job": "Classe"}
    )
    for metric, label in metrics.items():
        table[label] = _format_seed_stats(summary[metric]["mean"], summary[metric]["std"])
    order = {"default": 0, "baseline": 0, "tactical": 1, "aggressive": 2}
    table["_ord"] = table["Profilo"].map(order)
    table["Profilo"] = table["Profilo"].str.capitalize()
    return table.sort_values(["Algoritmo", "_ord"] + (["Classe"] if by_class else [])).drop(columns="_ord")


def build_profile_tables(grid_size, profile_df, by_class_df, sensitivity_df, tables_dir):
    for df, stem, subject in (
        (profile_df, "tabella_4_profili", "Scelte per profilo"),
        (by_class_df, "tabella_4_profili_per_classe", "Scelte per profilo e classe"),
    ):
        if not df.empty:
            save_table(
                _profile_table(df), tables_dir, stem,
                f"{subject} ({grid_size}x{grid_size}). Media e deviazione standard tra seed.",
                f"tab:{stem}_sz{grid_size}",
            )
    if sensitivity_df.empty:
        return

    per_seed = (
        sensitivity_df.assign(
            choice_change_pct=100 * sensitivity_df["action_changed"],
            shift_same_action_pct=sensitivity_df["max_probability_shift_pct"].where(
                sensitivity_df["action_changed"].eq(0)
            ),
        )
        .groupby(["algorithm", "train_seed"], as_index=False)
        .agg(
            states=("action_changed", "size"),
            changed=("choice_change_pct", "mean"),
            probability_shift=("max_probability_shift_pct", "mean"),
            same_action_shift=("shift_same_action_pct", "mean"),
        )
    )
    summary = per_seed.groupby("algorithm").agg({
        "states": "sum", "changed": ["mean", "std"],
        "probability_shift": ["mean", "std"], "same_action_shift": ["mean", "std"],
    })
    table = pd.DataFrame({
        "Algoritmo": summary.index,
        "Stati valutati": summary["states"]["sum"],
        "Scelta diversa (%)": _format_seed_stats(summary["changed"]["mean"], summary["changed"]["std"]),
        "Var. prob. (%)": _format_seed_stats(
            summary["probability_shift"]["mean"], summary["probability_shift"]["std"]
        ),
        "Var. prob. a scelta fissa (%)": _format_seed_stats(
            summary["same_action_shift"]["mean"], summary["same_action_shift"]["std"]
        ),
    })
    save_table(
        table, tables_dir, "tabella_4_sensibilita_profili",
        f"Sensibilità al profilo dell'unità attiva a stato fisso ({grid_size}x{grid_size}).",
        f"tab:sensibilita_sz{grid_size}",
    )


def plot_learning_curves(curves_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    max_step = curves_df["timestep"].max()
    n_bins = min(45, max(8, len(curves_df) // 8))
    bins = np.linspace(0, max_step, n_bins)
    df = curves_df.copy()
    df["step_bin"] = pd.cut(df["timestep"], bins=bins, labels=bins[1:]).astype(float)

    phase_bounds = (
        df.groupby("phase")["timestep"].max().sort_values().iloc[:-1].tolist()
    )

    for ax, col, ylabel, title in [
        (axes[0], "ep_reward", "Reward Medio per Episodio", f"Sample Efficiency: Reward ({grid_size}x{grid_size})"),
        (axes[1], "win", "Win Rate (%)", f"Convergenza Win Rate in Training ({grid_size}x{grid_size})"),
    ]:
        for algo in ["PPO", "DQN"]:
            sub = df[df["algorithm"] == algo].copy()
            if sub.empty:
                continue
            if col == "win":
                sub[col] = sub[col] * 100.0
            agg = (
                sub.groupby(["step_bin", "seed"], as_index=False)[col]
                .mean()
                .groupby("step_bin", as_index=False)[col]
                .agg(["mean", "std"])
                .fillna(0.0)
            )
            ax.plot(
                agg["step_bin"],
                agg["mean"],
                label=algo,
                color=PALETTE[algo],
                linewidth=2,
            )
            ax.fill_between(
                agg["step_bin"],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                color=PALETTE[algo],
                alpha=0.18,
            )

        y_min, y_max = ax.get_ylim()
        for idx, bound in enumerate(phase_bounds, start=2):
            ax.axvline(bound, color="#444444", linestyle=":", linewidth=1.1)
            # Stagger label heights slightly to prevent overlap between adjacent phases
            frac = 0.93 if idx % 2 == 0 else 0.85
            ax.text(bound, y_min + frac * (y_max - y_min), f" F{idx}", fontsize=7.5, color="#333333")

        ax.set_xlabel("Timesteps")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(figures_dir / "fig1_learning_curves.png", dpi=300)
    fig.savefig(figures_dir / "fig1_learning_curves.pdf")
    plt.close(fig)


def plot_curriculum_ablation(eval_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    rl_eval = eval_df[eval_df["algorithm"].isin(["PPO", "DQN"])].copy()
    phases = [p for p in PHASE_ORDER if p in rl_eval["phase"].unique()]
    phase_labels = [PHASE_SHORT_LABELS.get(p, p) for p in phases]

    summary = (
        rl_eval.groupby(["algorithm", "phase", "train_seed"], as_index=False)
        .agg(wr=("win", lambda s: s.mean() * 100.0))
        .groupby(["algorithm", "phase"], as_index=False)
        .agg(mean=("wr", "mean"), std=("wr", "std"))
        .fillna(0.0)
    )

    x = np.arange(len(phases))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, algo in enumerate(["PPO", "DQN"]):
        sub = summary[summary["algorithm"] == algo]
        if sub.empty:
            continue
        means = [
            sub[sub["phase"] == p]["mean"].values[0] if p in sub["phase"].values else 0.0
            for p in phases
        ]
        stds = [
            sub[sub["phase"] == p]["std"].values[0] if p in sub["phase"].values else 0.0
            for p in phases
        ]
        offset = -width / 2 if i == 0 else width / 2
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=3, label=algo, color=PALETTE[algo]
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)


    ax.set_xticks(x)
    ax.set_xticklabels(phase_labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Win Rate vs Baseline (%)")
    ax.set_title(f"Progressione Curriculum: Mappe (1→3) e Profili ({grid_size}x{grid_size})")
    ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(figures_dir / "fig2_curriculum_ablation.png", dpi=300)
    fig.savefig(figures_dir / "fig2_curriculum_ablation.pdf")
    plt.close(fig)


def plot_map_benchmark(eval_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    final_eval = eval_df[eval_df["phase"].isin(["fase7_multiprofile", "heuristic"])].copy()
    maps = sorted(final_eval["map_id"].dropna().unique().astype(int).tolist())
    algos = ["Baseline", "PPO", "DQN"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(maps))
    width = 0.26

    for ax, metric, ylabel, title, ylim in [
        (axes[0], "win", "Win Rate (%)", f"Win Rate per Mappa ({grid_size}x{grid_size})", (0, 112)),
        (axes[1], "turns", "Turni Medi per Battaglia", f"Efficienza Tattica ({grid_size}x{grid_size})", None),
    ]:
        for idx, algo in enumerate(algos):
            sub = final_eval[final_eval["algorithm"] == algo].copy()
            if sub.empty:
                continue
            if metric == "win":
                sub[metric] = sub[metric] * 100.0
            agg = (
                sub.groupby(["map_id", "train_seed"], as_index=False)[metric]
                .mean()
                .groupby("map_id", as_index=False)[metric]
                .agg(["mean", "std"])
                .fillna(0.0)
            )
            means = [
                agg[agg["map_id"] == m]["mean"].values[0] if m in agg["map_id"].values else 0.0
                for m in maps
            ]
            stds = [
                agg[agg["map_id"] == m]["std"].values[0] if m in agg["map_id"].values else 0.0
                for m in maps
            ]
            bars = ax.bar(
                x + (idx - 1) * width,
                means,
                width,
                yerr=stds,
                capsize=3,
                label=algo,
                color=PALETTE[algo],
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels([f"Mappa {m}" for m in maps])
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    plt.tight_layout()
    fig.savefig(figures_dir / "fig3_map_benchmark.png", dpi=300)
    fig.savefig(figures_dir / "fig3_map_benchmark.pdf")
    plt.close(fig)


def plot_arena_sideswap(arena_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    if arena_df.empty:
        return

    configs = [
        ("Totale Bilanciato", None),
        ("Lato B (DQN=Ally)", "DQN_ally_vs_PPO_enemy"),
        ("Lato A (PPO=Ally)", "PPO_ally_vs_DQN_enemy"),
    ]
    labels = [c[0] for c in configs]
    ppo_vals, draw_vals, dqn_vals = [], [], []

    for _, key in configs:
        sub = arena_df if key is None else arena_df[arena_df["side_config"] == key]
        ppo_vals.append((sub["outcome"] == "PPO").mean() * 100.0)
        draw_vals.append((sub["outcome"] == "Draw").mean() * 100.0)
        dqn_vals.append((sub["outcome"] == "DQN").mean() * 100.0)

    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))

    b1 = ax.barh(y, ppo_vals, color=PALETTE["PPO"], label="Vittoria PPO")
    b2 = ax.barh(y, draw_vals, left=ppo_vals, color=PALETTE["Draw"], label="Pareggio (Draw)")
    left_dqn = np.array(ppo_vals) + np.array(draw_vals)
    b3 = ax.barh(y, dqn_vals, left=left_dqn, color=PALETTE["DQN"], label="Vittoria DQN")

    draw_rgb = matplotlib.colors.to_rgb(PALETTE["Draw"])
    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            if w >= 6.0:
                is_draw = bar.get_facecolor()[:3] == draw_rgb
                ax.text(
                    bar.get_x() + w / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}%",
                    ha="center",
                    va="center",
                    color="black" if is_draw else "white",
                    fontweight="bold",
                    fontsize=8.5,
                )

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Percentuale di Esiti (%)")
    ax.set_title(f"Scontro Diretto in Arena PPO vs DQN ({grid_size}x{grid_size})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)

    plt.tight_layout()
    fig.savefig(figures_dir / "fig4_arena_sideswap.png", dpi=300)
    fig.savefig(figures_dir / "fig4_arena_sideswap.pdf")
    plt.close(fig)


def plot_behavioral_profiles(profile_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    if profile_df.empty:
        return

    present = set(profile_df["profile"].dropna().unique())
    base_name = "default" if "default" in present else "baseline"
    profiles = [base_name, "tactical", "aggressive"]
    profile_labels = [p.capitalize() for p in profiles]
    metrics = [
        ("attack_pct", "Ingaggi Offensivi (%)", "#1f4e78"),
        ("fort_pct", "Presidio Forti (%)", "#2e8b57"),
        ("heal_pct", "Utilizzo Cure (%)", "#d95f02"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
    x = np.arange(len(profiles))
    width = 0.25

    for ax, algo in zip(axes, ["PPO", "DQN"]):
        sub = profile_df[profile_df["algorithm"] == algo]
        if sub.empty:
            continue
        for idx, (col, label, color) in enumerate(metrics):
            agg = (
                sub.groupby(["profile", "train_seed"], as_index=False)[col]
                .mean()
                .groupby("profile", as_index=False)[col]
                .agg(["mean", "std"])
                .set_index("profile")
                .reindex(profiles)
            )

            bars = ax.bar(
                x + (idx - 1) * width,
                agg["mean"],
                width,
                yerr=agg["std"].fillna(0.0),
                capsize=3,
                label=label,
                color=color,
            )
            ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=7.5)

        ax.set_xticks(x)
        ax.set_xticklabels(profile_labels)
        ax.set_ylim(0, 105)
        ax.set_title(f"Profili Comportamentali — {algo} ({grid_size}x{grid_size})")
        if algo == "PPO":
            ax.set_ylabel("Frequenza sulle Azioni Totali (%)")
        ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(figures_dir / "fig5_behavioral_profiles.png", dpi=300)
    fig.savefig(figures_dir / "fig5_behavioral_profiles.pdf")
    plt.close(fig)


def plot_profile_sensitivity(
    profile_df: pd.DataFrame, sensitivity_df: pd.DataFrame, figures_dir: Path, grid_size: int,
):
    rates = _opportunity_rates_by_seed(profile_df, ["algorithm", "profile", "train_seed"])
    rates = rates.dropna(how="all")
    if rates.empty and sensitivity_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    if not sensitivity_df.empty:
        jobs = sorted(sensitivity_df["job"].dropna().unique().tolist())
        x_j = np.arange(len(jobs))
        width = 0.36
        max_y = 45.0
        for i, algo in enumerate(["PPO", "DQN"]):
            sub = sensitivity_df[sensitivity_df["algorithm"] == algo]
            if sub.empty:
                continue
            sub = sub.assign(chg=100.0 * sub["action_changed"])
            agg = (
                sub.groupby(["job", "train_seed"], as_index=False)["chg"]
                .mean()
                .groupby("job")["chg"]
                .agg(["mean", "std"])
                .reindex(jobs)
            )
            present = agg["mean"].notna()
            means = agg.loc[present, "mean"].to_numpy()
            stds = agg.loc[present, "std"].fillna(0.0).to_numpy()
            offset = -width / 2 if i == 0 else width / 2
            bars = axes[0].bar(
                x_j[present] + offset, means, width, yerr=stds, capsize=3,
                label=algo, color=PALETTE[algo],
            )
            max_y = max(max_y, (means + stds).max(initial=0) + 6)
            for bar, m, s in zip(bars, means, stds):
                axes[0].text(
                    bar.get_x() + bar.get_width() / 2,
                    m + s + 0.8,
                    f"{m:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        axes[0].set_xticks(x_j)
        axes[0].set_xticklabels(jobs)
        axes[0].set_ylim(0, max_y)
        axes[0].set_ylabel("Cambio Azione a Stato Fisso (%)")
        axes[0].set_title(f"Sensibilità al Profilo per Classe ({grid_size}x{grid_size})")
        axes[0].legend()
    else:
        axes[0].set_axis_off()

    if not rates.empty:
        rates = rates.reset_index()
        present = set(rates["profile"].dropna().unique())
        base_name = "default" if "default" in present else "baseline"
        profiles = [base_name, "tactical", "aggressive"]
        x_p = np.arange(len(profiles))
        combos = [
            ("PPO", "attack_when_possible_pct", "PPO — Attacco se poss.", PALETTE["PPO"], "-"),
            ("DQN", "attack_when_possible_pct", "DQN — Attacco se poss.", PALETTE["DQN"], "-"),
            ("PPO", "heal_when_possible_pct", "PPO — Cura se poss.", PALETTE["PPO"], "--"),
            ("DQN", "heal_when_possible_pct", "DQN — Cura se poss.", PALETTE["DQN"], "--"),
        ]
        for algo, col, label, color, ls in combos:
            if col not in rates:
                continue
            sub = rates.loc[rates["algorithm"].eq(algo), ["profile", col]].dropna()
            if sub.empty:
                continue
            agg = sub.groupby("profile")[col].agg(["mean", "std"]).reindex(profiles)
            axes[1].errorbar(
                x_p,
                agg["mean"],
                yerr=agg["std"].fillna(0.0),
                label=label,
                color=color,
                linestyle=ls,
                marker="o",
                linewidth=2,
                capsize=3,
            )
        axes[1].set_xticks(x_p)
        axes[1].set_xticklabels([p.capitalize() for p in profiles])
        axes[1].set_ylim(0, 105)
        axes[1].set_ylabel("Frequenza sulle Opportunità (%)")
        axes[1].set_title(f"Scelte Condizionate alle Opportunità ({grid_size}x{grid_size})")
        axes[1].legend(loc="lower right")
    else:
        axes[1].set_axis_off()

    plt.tight_layout()
    fig.savefig(figures_dir / "fig6_profile_sensitivity.png", dpi=300)
    fig.savefig(figures_dir / "fig6_profile_sensitivity.pdf")
    plt.close(fig)


def plot_profiles_by_class(by_class_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    if by_class_df.empty:
        return

    jobs = sorted(by_class_df["job"].dropna().unique().tolist())
    metrics_map = [
        ("attack_pct", "Attacchi (%)"),
        ("melee_pct", "Mischia (%)"),
        ("heal_pct", "Cure (%)"),
        ("fort_pct", "Forti (%)"),
    ]

    values = [metric for metric, _ in metrics_map]
    per_seed = by_class_df.pivot_table(
        index=["algorithm", "job", "train_seed"], columns="profile", values=values,
    )
    profiles = per_seed.columns.get_level_values("profile")
    if not {"aggressive", "tactical"}.issubset(profiles):
        return
    delta = per_seed.xs("aggressive", axis=1, level="profile").sub(
        per_seed.xs("tactical", axis=1, level="profile")
    ).groupby(level=["algorithm", "job"]).mean()
    if delta.dropna(how="all").empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    vmax = max(10.0, delta.abs().max().max())
    im = None

    for ax, algo in zip(axes, ["PPO", "DQN"]):
        if algo not in delta.index.get_level_values("algorithm"):
            ax.set_axis_off()
            continue
        mat = delta.loc[algo].reindex(index=jobs, columns=values).to_numpy()

        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.grid(False)
        ax.set_xticks(np.arange(len(metrics_map)))
        ax.set_xticklabels([m[1] for m in metrics_map])
        ax.set_yticks(np.arange(len(jobs)))
        ax.set_yticklabels(jobs)
        ax.set_title(f"Δ (Aggressive − Tactical) — {algo} ({grid_size}x{grid_size})")
        for r in range(len(jobs)):
            for c in range(len(metrics_map)):
                val = mat[r, c]
                ax.text(
                    c,
                    r,
                    f"{val:+.1f}%" if pd.notna(val) else "—",
                    ha="center",
                    va="center",
                    color="white" if abs(val) > 0.55 * vmax else "black",
                    fontsize=8.5,
                    fontweight="bold",
                )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
        cbar.set_label("Differenza Aggressive − Tactical (punti %)")

    fig.savefig(figures_dir / "fig7_profiles_by_class.png", dpi=300, bbox_inches="tight")
    fig.savefig(figures_dir / "fig7_profiles_by_class.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_cross_size_scalability(
    eval_df: pd.DataFrame, time_df: pd.DataFrame, root_figures_dir: Path
):
    sizes = sorted(eval_df["grid_size"].unique().tolist())
    if len(sizes) <= 1:
        return

    final_eval = eval_df[eval_df["phase"].isin(["fase7_multiprofile", "heuristic"])].copy()
    x = np.arange(len(sizes))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for algo in ["Baseline", "PPO", "DQN"]:
        sub = final_eval[final_eval["algorithm"] == algo]
        if sub.empty:
            continue
        per_s = sub.groupby(["grid_size", "train_seed"], as_index=False).agg(
            wr=("win", lambda s: s.mean() * 100.0)
        )
        agg = per_s.groupby("grid_size")["wr"].agg(["mean", "std"]).reindex(sizes)
        axes[0].errorbar(
            x,
            agg["mean"],
            yerr=agg["std"].fillna(0.0),
            label=algo,
            color=PALETTE[algo],
            marker="o",
            linewidth=2,
            capsize=4,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{s}x{s}" for s in sizes])
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel("Win Rate Finale vs Baseline (%)")
    axes[0].set_title("Vittorie per Dimensione della Griglia")
    axes[0].legend()

    width = 0.35
    total_times = time_df.groupby(["algorithm", "grid_size", "seed"], as_index=False)["seconds"].sum()
    for i, algo in enumerate(["PPO", "DQN"]):
        sub = total_times[total_times["algorithm"] == algo]
        if sub.empty:
            continue
        agg = sub.groupby("grid_size")["seconds"].agg(["mean", "std"]).reindex(sizes)
        bars = axes[1].bar(
            x + (-width / 2 if i == 0 else width / 2),
            agg["mean"].fillna(0.0),
            width,
            yerr=agg["std"].fillna(0.0),
            capsize=3,
            label=algo,
            color=PALETTE[algo],
        )
        axes[1].bar_label(bars, fmt="%.0fs", padding=2, fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{s}x{s}" for s in sizes])
    axes[1].set_ylabel("Tempo Medio Training per Seed (s)")
    axes[1].set_title("Costo Computazionale per Dimensione Griglia")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(root_figures_dir / "fig8_grid_scalability.png", dpi=300)
    fig.savefig(root_figures_dir / "fig8_grid_scalability.pdf")
    plt.close(fig)


# Generates the comparison table against baseline across softmax temperatures
def build_difficulty_table(grid_size: int, diff_df: pd.DataFrame, tables_dir: Path):
    if diff_df.empty:
        return

    rows = []
    difficulties = [d for d in DIFFICULTY_ORDER if d in diff_df["difficulty"].unique()]
    for algo in ["Baseline", "PPO", "DQN"]:
        for diff in difficulties:
            sub = diff_df[(diff_df["algorithm"] == algo) & (diff_df["difficulty"] == diff)]
            if sub.empty:
                continue
            per_seed = sub.groupby("train_seed", as_index=False).agg(
                wr=("win", lambda s: s.mean() * 100.0),
                turns=("turns", "mean"),
                rew=("ep_reward", "mean"),
            )
            wr_std = per_seed["wr"].std(ddof=1) if len(per_seed) > 1 else 0.0
            rew_mean = per_seed["rew"].mean()
            rew_std = per_seed["rew"].std(ddof=1) if len(per_seed) > 1 else 0.0
            rew_str = "—" if pd.isna(rew_mean) else f"{rew_mean:.2f} ± {rew_std:.2f}"
            rows.append(
                {
                    "Modello": algo,
                    "Difficoltà Softmax": DIFFICULTY_LABELS.get(diff, diff),
                    "Win Rate (%)": f"{per_seed['wr'].mean():.1f} ± {wr_std:.1f}",
                    "Turni Medi": f"{per_seed['turns'].mean():.2f}",
                    "Reward Medio": rew_str,
                }
            )

    save_table(
        pd.DataFrame(rows),
        tables_dir,
        "tabella_6_difficolta_softmax",
        f"Prestazioni rispetto alla difficoltà softmax dell'avversario ({grid_size}x{grid_size}). Media e deviazione standard tra seed.",
        f"tab:difficulty_softmax_sz{grid_size}",
    )


def plot_difficulty_softmax(diff_df: pd.DataFrame, figures_dir: Path, grid_size: int):
    if diff_df.empty:
        return

    difficulties = [d for d in DIFFICULTY_ORDER if d in diff_df["difficulty"].unique()]
    x = np.arange(len(difficulties))
    width = 0.26

    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    algos = [a for a in ["Baseline", "PPO", "DQN"] if a in diff_df["algorithm"].unique()]
    offsets = np.linspace(-(len(algos) - 1) / 2, (len(algos) - 1) / 2, len(algos)) * width

    for offset, algo in zip(offsets, algos):
        means, stds = [], []
        for diff in difficulties:
            sub = diff_df[(diff_df["algorithm"] == algo) & (diff_df["difficulty"] == diff)]
            if sub.empty:
                means.append(0.0)
                stds.append(0.0)
                continue
            per_seed = sub.groupby("train_seed")["win"].mean() * 100.0
            means.append(float(per_seed.mean()))
            stds.append(float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0)
        bars = ax.bar(
            x + offset, means, width, yerr=stds, capsize=3, label=algo, color=PALETTE[algo]
        )
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([DIFFICULTY_LABELS.get(d, d) for d in difficulties])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Win Rate vs Baseline (%)")
    ax.set_title(f"Robustezza alle Difficoltà Softmax della Baseline ({grid_size}x{grid_size})")
    ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(figures_dir / "fig8_difficulty_softmax.png", dpi=300)
    fig.savefig(figures_dir / "fig8_difficulty_softmax.pdf")
    plt.close(fig)


# Generates the cross-grid-size scalability comparison table
def build_cross_size_summary(
    eval_df: pd.DataFrame, time_df: pd.DataFrame, root_tables_dir: Path
):
    sizes = sorted(eval_df["grid_size"].unique().tolist())
    if len(sizes) <= 1:
        return

    final_eval = eval_df[eval_df["phase"].isin(["fase7_multiprofile", "heuristic"])].copy()
    total_times = (
        time_df.groupby(["algorithm", "grid_size", "seed"], as_index=False)["seconds"]
        .sum()
        .groupby(["algorithm", "grid_size"], as_index=False)["seconds"]
        .mean()
    )

    rows = []
    for sz in sizes:
        sub_sz = final_eval[final_eval["grid_size"] == sz]
        for algo in ["Baseline", "PPO", "DQN"]:
            sub = sub_sz[sub_sz["algorithm"] == algo]
            if sub.empty:
                continue
            per_s = sub.groupby("train_seed", as_index=False).agg(
                wr=("win", lambda s: s.mean() * 100.0),
                turns=("turns", "mean"),
            )
            wr_std = per_s["wr"].std(ddof=1) if len(per_s) > 1 else 0.0
            t_match = total_times[
                (total_times["algorithm"] == algo) & (total_times["grid_size"] == sz)
            ]
            t_str = f"{t_match['seconds'].values[0]:.1f}" if not t_match.empty else "—"
            rows.append(
                {
                    "Griglia": f"{sz}x{sz}",
                    "Modello": algo,
                    "Win Rate (%)": f"{per_s['wr'].mean():.1f} ± {wr_std:.1f}",
                    "Turni Medi": f"{per_s['turns'].mean():.2f}",
                    "Tempo Totale Train (s)": t_str,
                }
            )

    save_table(
        pd.DataFrame(rows),
        root_tables_dir,
        "tabella_5_scalabilita_griglie",
        "Confronto delle prestazioni al crescere della dimensione della griglia.",
        "tab:grid_scalability",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Genera tabelle e grafici per la tesi.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--profiles-only", action="store_true",
        help="Genera il report dei profili dai log di valutazione.",
    )
    modes.add_argument(
        "--arena-only", action="store_true",
        help="Genera tabelle e grafico dai log dell'arena.",
    )
    modes.add_argument(
        "--difficulty-only", action="store_true",
        help="Genera tabella e grafico dai log delle difficoltà softmax.",
    )
    args = parser.parse_args(argv)

    logs_dir = args.results_dir / "logs"
    root_tables_dir = args.results_dir / "tables"
    root_figures_dir = args.results_dir / "figures"
    root_tables_dir.mkdir(parents=True, exist_ok=True)
    root_figures_dir.mkdir(parents=True, exist_ok=True)

    setup_matplotlib_style()

    def read_optional_log(name):
        path = logs_dir / name
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()

    def for_size(df, size):
        return df[df["grid_size"].eq(size)] if not df.empty else df

    full_report = not (args.profiles_only or args.arena_only or args.difficulty_only)
    if full_report or args.profiles_only:
        profile_df = read_optional_log("profile_behavior.csv")
        by_class_df = read_optional_log("profile_behavior_by_class.csv")
        sensitivity_df = read_optional_log("profile_sensitivity.csv")
    if full_report or args.arena_only:
        arena_df = read_optional_log("arena_eval.csv")
    if full_report or args.difficulty_only:
        difficulty_df = read_optional_log("difficulty_eval.csv")

    if args.profiles_only:
        sizes = sorted({
            size
            for df in (profile_df, by_class_df, sensitivity_df) if not df.empty
            for size in df["grid_size"].unique()
        })
        if not sizes:
            parser.error(f"Valutazione dei profili mancante in {logs_dir}")
    elif args.arena_only:
        if arena_df.empty:
            parser.error(f"Valutazione dell'arena mancante in {logs_dir}")
        sizes = sorted(arena_df["grid_size"].unique())
    elif args.difficulty_only:
        if difficulty_df.empty:
            parser.error(f"Valutazione difficoltà softmax mancante in {logs_dir}")
        sizes = sorted(difficulty_df["grid_size"].unique())
    else:
        curves_df = pd.read_csv(logs_dir / "training_curves.csv")
        eval_df = pd.read_csv(logs_dir / "baseline_eval.csv")
        time_df = pd.read_csv(logs_dir / "training_times.csv")
        sizes = sorted(eval_df["grid_size"].unique())

    sizes = sorted(set(sizes).intersection(DB_Maps))
    if not sizes:
        parser.error(f"Nessun risultato per le griglie attive {tuple(DB_Maps)} in {logs_dir}")

    for sz in sizes:
        tables_dir = root_tables_dir / f"sz{sz}"
        figures_dir = root_figures_dir / f"sz{sz}"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        if full_report or args.profiles_only:
            p_sz = for_size(profile_df, sz)
            by_class_sz = for_size(by_class_df, sz)
            sensitivity_sz = for_size(sensitivity_df, sz)
            build_profile_tables(sz, p_sz, by_class_sz, sensitivity_sz, tables_dir)
            plot_behavioral_profiles(p_sz, figures_dir, sz)
            plot_profile_sensitivity(p_sz, sensitivity_sz, figures_dir, sz)
            plot_profiles_by_class(by_class_sz, figures_dir, sz)
        if full_report or args.arena_only:
            a_sz = for_size(arena_df, sz)
            build_arena_tables(sz, a_sz, tables_dir)
            plot_arena_sideswap(a_sz, figures_dir, sz)
        if full_report or args.difficulty_only:
            d_sz = for_size(difficulty_df, sz)
            build_difficulty_table(sz, d_sz, tables_dir)
            plot_difficulty_softmax(d_sz, figures_dir, sz)
        if full_report:
            c_sz = for_size(curves_df, sz)
            e_sz = for_size(eval_df, sz)
            t_sz = for_size(time_df, sz)
            build_tables_for_size(sz, e_sz, t_sz, tables_dir)
            plot_learning_curves(c_sz, figures_dir, sz)
            plot_curriculum_ablation(e_sz, figures_dir, sz)
            plot_map_benchmark(e_sz, figures_dir, sz)

    if full_report and len(sizes) > 1:
        active_eval = eval_df[eval_df["grid_size"].isin(sizes)]
        build_cross_size_summary(active_eval, time_df, root_tables_dir)
        plot_cross_size_scalability(active_eval, time_df, root_figures_dir)

    print(f"Tabelle (Markdown + LaTeX) salvate in: {root_tables_dir.resolve()}")
    print(f"Grafici (PNG 300 DPI + PDF) salvati in: {root_figures_dir.resolve()}")


if __name__ == "__main__":
    main()
