"""
Utility functions for visualization styling, file persistence, formatting, and logging.
"""

import os
import sys

# Force headless Matplotlib backend before importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Safely reconfigure stdout and stderr for UTF-8 on Windows
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import seaborn as sns
from tabulate import tabulate

PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]

def set_custom_theme():
    """
    Sets a consistent, non-default visual theme for all Seaborn and Matplotlib plots.
    Uses a custom palette and clean grid styling to adhere to professional presentation standards.
    """
    sns.set_theme(style="darkgrid", font="sans-serif")
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 1.2
    plt.rcParams["grid.color"] = "#e0e0e0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.alpha"] = 0.6
    sns.set_palette(PALETTE)

def save_figure(fig, filename, folder="outputs/figures"):
    """
    Saves a Matplotlib figure to disk under the specified output directory.

    Parameters:
    - fig (matplotlib.figure.Figure): Figure object to save.
    - filename (str): Relative filename (e.g., 'eda/class_distribution.png').
    - folder (str): Top-level output figures folder.
    """
    filepath = os.path.join(folder, filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    print(f"[SAVED FIGURE] -> {filepath}")

def print_formatted_table(data, headers="firstrow", title=None):
    """
    Prints tabular data in a clean, human-readable GitHub Markdown table format using tabulate.

    Parameters:
    - data (list or pd.DataFrame): Data structure to format.
    - headers (str or list): Table headers.
    - title (str, optional): Header title for the table block.
    """
    if title:
        print(f"\n--- {title} ---")
    if hasattr(data, "to_dict"):
        print(tabulate(data, headers="keys", tablefmt="github", showindex=False))
    else:
        print(tabulate(data, headers=headers, tablefmt="github"))

def explain_step(step_number, step_title, what_was_found, why_it_matters):
    """
    Prints a structured plain-language summary after each step explaining what was found
    and why it matters for downstream pipeline decisions.

    Parameters:
    - step_number (int/str): Step identifier.
    - step_title (str): Name of the step.
    - what_was_found (str): Clear narrative summary of findings.
    - why_it_matters (str): Technical or business justification for the next step.
    """
    print("\n" + "="*80)
    print(f"STEP {step_number}: {step_title}")
    print("="*80)
    print(f"WHAT WAS FOUND:\n  {what_was_found}")
    print(f"\nWHY IT MATTERS:\n  {why_it_matters}")
    print("="*80 + "\n")
