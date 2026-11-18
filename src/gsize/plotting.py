"""Figure style shared by all figures: paper-like, black axes, large fonts, fixed colours."""

import matplotlib
import matplotlib.pyplot as plt

from gsize import config

RED, BLUE = '#e41a1c', '#0066cc'
# broad environments (derived from the sub-habitat name)
ENV_COLORS = {'Marine': '#2a78d6', 'Freshwater': '#17becf', 'Terrestrial': '#8c564b',
              'Anthropogenic': '#eb6834', 'Animal': '#1baf7a', 'Human': '#eda100'}
# phyla, fixed by NAME so the same phylum always has the same colour
PHYLUM_COLORS = {'Pseudomonadota': '#E69F00', 'Bacillota_A': '#0072B2', 'Bacteroidota': '#009E73',
                 'Actinomycetota': '#CC79A7', 'Bacillota': '#D55E00', 'Bacillota_I': '#56B4E9',
                 'Verrucomicrobiota': '#7f3c8d', 'Cyanobacteriota': '#F0E442', 'other': '#c8c8c4'}


def setup():
    """Global matplotlib settings. Arial if installed, otherwise a similar font."""
    matplotlib.use('Agg')                       # draw to files, no window needed
    plt.rcParams.update({'svg.fonttype': 'none',   # text stays editable in SVG
                         'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                         'axes.spines.top': False, 'axes.spines.right': False})


def black_axes(ax):
    """Black, slightly thicker left and bottom axes with outward ticks (paper style)."""
    for sp in ['left', 'bottom']:
        ax.spines[sp].set_color('black')
        ax.spines[sp].set_linewidth(1.2)
    ax.tick_params(direction='out', length=5, width=1.2, color='black')


def save(fig, name, dpi=300):
    """Save as PNG and SVG (never PDF) in results/figures/."""
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(config.FIGURES / f'{name}.{ext}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print('saved', name)
