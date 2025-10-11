import os

import matplotlib.pyplot as plt
import numpy as np

_SHOW = os.environ.get("SWARMETHICS_SHOW_PLOTS", "0") == "1"

def plot_convergence(history_df, out_path=None):
    plt.figure()
    plt.plot(history_df["iter"], history_df["mean_fitness"])
    plt.xlabel("Iteration")
    plt.ylabel("Mean Fitness")
    plt.title("Convergence")
    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:  # Only create if path has a directory component
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, dpi=200)
    if _SHOW:
        plt.show()
    plt.close()

def plot_boxplot(summary_df, metric, out_path=None, title=None):
    plt.figure(figsize=(8, 5))
    summary_df.boxplot(column=metric, by="algo")
    plt.title(title or f"{metric} by algo")
    plt.suptitle("")
    plt.xlabel("Algorithm")
    plt.ylabel(metric)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.tight_layout()
    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:  # Only create if path has a directory component
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    if _SHOW:
        plt.show()
    plt.close()


def plot_mean_convergence(metric_frames: dict, metric: str, out_path: str = None,
                          title: str = None, ylabel: str = None, xlabel: str = 'Iteration'):
    plt.figure()
    for algo, df in metric_frames.items():
        if df.empty:
            continue
        df = df.sort_values('iter')
        plt.plot(df['iter'], df['mean'], label=algo)
        if {'lower', 'upper'}.issubset(df.columns):
            plt.fill_between(df['iter'], df['lower'], df['upper'], alpha=0.15)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel or metric.replace('_', ' ').title())
    if title:
        plt.title(title)
    plt.legend()
    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:  # Only create if path has a directory component
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    if _SHOW:
        plt.show()
    plt.close()


def plot_radar(values_map: dict, labels: list[str], out_path: str = None,
               title: str = None):
    if not values_map:
        return
    num_axes = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_axes, endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))

    fig = plt.figure()
    ax = fig.add_subplot(111, polar=True)
    for algo, values in values_map.items():
        vals = np.asarray(values, dtype=float)
        if vals.size != num_axes:
            continue
        vals = np.concatenate((vals, [vals[0]]))
        ax.plot(angles, vals, label=algo)
        ax.fill(angles, vals, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([lab.title() for lab in labels])
    ax.set_ylim(0.0, 1.0)
    if title:
        ax.set_title(title, y=1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1))
    if out_path:
        dir_name = os.path.dirname(out_path)
        if dir_name:  # Only create if path has a directory component
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    if _SHOW:
        plt.show()
    plt.close()
