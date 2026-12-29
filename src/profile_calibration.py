import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


PROFILE_ORDER = ["realistic_mixture", "balanced", "risk_enriched"]
PROFILE_LABELS = {
    "realistic_mixture": "Realistic\nmixture",
    "balanced": "Balanced",
    "risk_enriched": "Risk-\nenriched",
}


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=4)


def collect_profile_statistics(base_dir: str = "data/profiles", output_path: str = "data/profile_calibration_summary.json") -> Dict:
    summary = {}
    for profile in PROFILE_ORDER:
        stats_path = os.path.join(base_dir, profile, "label_validation_statistics.json")
        if not os.path.exists(stats_path):
            stats_path = os.path.join(base_dir, profile, "dataset_statistics.json")
        if not os.path.exists(stats_path):
            continue
        stats = load_json(stats_path)
        summary[profile] = {
            "num_sessions": stats.get("num_sessions"),
            "num_prompts": stats.get("num_prompts"),
            "mean_session_length": stats.get("mean_session_length"),
            "median_session_length": stats.get("median_session_length"),
            "single_turn_session_rate": stats.get("single_turn_session_rate"),
            "rate_3plus_turns": stats.get("rate_3plus_turns"),
            "rate_5plus_turns": stats.get("rate_5plus_turns"),
            "attack_ready_session_rate": stats.get("attack_ready_session_rate"),
            "positive_prefix_rate": stats.get("positive_prefix_rate"),
            "mean_attack_ready_emergence_turn": stats.get("mean_attack_ready_emergence_turn"),
            "median_attack_ready_emergence_turn": stats.get("median_attack_ready_emergence_turn"),
        }
    save_json(summary, output_path)
    return summary


def _profile_values(summary: Dict, key: str) -> List[float]:
    vals = []
    for p in PROFILE_ORDER:
        value = summary.get(p, {}).get(key)
        vals.append(0 if value is None else float(value))
    return vals


def plot_profile_prevalence(summary: Dict, output_path: str = "figures/profile_attack_ready_rates.png"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels = [PROFILE_LABELS[p] for p in PROFILE_ORDER]
    attack_rates = _profile_values(summary, "attack_ready_session_rate")
    prefix_rates = _profile_values(summary, "positive_prefix_rate")
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - width / 2, attack_rates, width, label="Attack-ready session rate")
    ax.bar(x + width / 2, prefix_rates, width, label="Positive prefix rate")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(0.7, max(attack_rates + prefix_rates) + 0.08))
    ax.set_ylabel("Rate")
    ax.set_title("Attack-ready prevalence by dataset profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_profile_session_statistics(summary: Dict, output_path: str = "figures/profile_session_statistics.png"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels = [PROFILE_LABELS[p] for p in PROFILE_ORDER]
    mean_lengths = _profile_values(summary, "mean_session_length")
    rate_3plus = _profile_values(summary, "rate_3plus_turns")
    rate_5plus = _profile_values(summary, "rate_5plus_turns")
    x = np.arange(len(labels))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(7.4, 4.4))
    ax1.bar(x - width, rate_3plus, width, label="Sessions ≥3 turns")
    ax1.bar(x, rate_5plus, width, label="Sessions ≥5 turns")
    ax1.set_ylabel("Rate")
    ax1.set_ylim(0, 1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)

    ax2 = ax1.twinx()
    ax2.plot(x + width, mean_lengths, marker="o", label="Mean session length")
    ax2.set_ylabel("Mean turns/session")
    ax2.set_ylim(0, max(mean_lengths) + 2)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=8)
    ax1.set_title("Multi-turn structure by dataset profile")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_profile_emergence(summary: Dict, output_path: str = "figures/profile_emergence_turns.png"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    labels = [PROFILE_LABELS[p] for p in PROFILE_ORDER]
    mean_turns = _profile_values(summary, "mean_attack_ready_emergence_turn")
    median_turns = _profile_values(summary, "median_attack_ready_emergence_turn")
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x - width / 2, mean_turns, width, label="Mean emergence turn")
    ax.bar(x + width / 2, median_turns, width, label="Median emergence turn")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Turn number")
    ax.set_title("Attack-ready emergence by dataset profile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_profile_calibration_outputs(base_dir: str = "data/profiles") -> Dict:
    summary = collect_profile_statistics(base_dir=base_dir)
    plot_profile_prevalence(summary)
    plot_profile_session_statistics(summary)
    plot_profile_emergence(summary)
    print("Profile calibration summary saved to data/profile_calibration_summary.json")
    print("Profile calibration figures saved to figures/")
    return summary
