# AI use: written by Claude (Anthropic), 9 Dec 2026.
# My request: one plot style and a function to save figures.
# Details: docs/AI_USE.txt.
"""Shared figure style for my project.

One colour per household scenario, print-friendly.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Colour-blind safe as a set of three. I pair each colour with its own
# marker so identity never relies on colour alone.
SCENARIO_COLORS = {
    'single': '#257de0',
    'family_one': '#f47230',
    'family_two': '#00b894',
}
SCENARIO_MARKERS = {'single': 'o', 'family_one': 's', 'family_two': '^'}
SCENARIO_LABELS = {
    'single': 'Single',
    'family_one': 'Family, one earner',
    'family_two': 'Family, two earners',
}
NEUTRAL = '#9c9c9c'
TEXT = '#191919'
TEXT_SECONDARY = '#666666'

# Diverging blue <-> red with a grey midpoint.
DIVERGING = LinearSegmentedColormap.from_list(
    'blue_grey_red',
    ['#1757ac', '#84b9f3', '#efefef', '#f39a9a', '#c22f30'],
)


def set_style():
    plt.rcParams.update({
        'figure.dpi': 110,
        'savefig.dpi': 200,
        'font.size': 9,
        'axes.titlesize': 11,
        'axes.titleweight': 'bold',
        'axes.titlelocation': 'left',
        'axes.labelsize': 9,
        'axes.labelcolor': TEXT_SECONDARY,
        'axes.edgecolor': '#bdbdbd',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.color': '#e6e6e6',
        'grid.linewidth': 0.6,
        'xtick.color': TEXT_SECONDARY,
        'ytick.color': TEXT_SECONDARY,
        'legend.frameon': False,
        'text.color': TEXT,
        'pdf.fonttype': 42,
    })


def save_figure(fig, root, name):
    """Save a figure as PNG (notebook, slides) and PDF (LaTeX report)."""
    folder = Path(root) / 'outputs' / 'figures'
    folder.mkdir(parents=True, exist_ok=True)
    # Without a creation date the PDF is identical on every run.
    fig.savefig(folder / f'{name}.png', bbox_inches='tight')
    fig.savefig(folder / f'{name}.pdf', bbox_inches='tight',
                metadata={'CreationDate': None})
    return folder / f'{name}.png'
