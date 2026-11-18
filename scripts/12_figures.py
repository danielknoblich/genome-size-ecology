# =============================================================================
# Step 12 — all figures, drawn from the result tables (nothing is recomputed)
#
#   fig1_habitats          A: genome size by main sub-habitat; B: phylum mix per sub-habitat
#   fig2a_h1_by_rank       H1: R² of the relatives' mean by taxonomic rank (+ closest relative)
#   fig2b_h1_by_distance   H1: R² of copying the closest relative, by distance to it
#   fig3_h2a_contrasts     H2a: habitat differences, all mOTUs -> within family -> within genus
#   fig4a_h2b_shuffles     H2b: partners more similar than sizes shuffled within ... groups
#   fig4b_h2b_by_habitat   H2b: the strictest shuffle per habitat
#   fig5a_h3_prediction    H3: R² of the three random forests for hidden genera / families / orders
#   fig5b_h3_sensitivity   H3 with 5 relatives and ecology without partner sizes
#   fig6_robustness        traffic-light table: do the key results hold in 7 data versions?
#
# Error bars always show real uncertainty (bootstrap or permutation), never spread of the data.
# Output: results/figures/*.png (300 dpi) and *.svg
# Runtime: ~30 seconds.
# =============================================================================

# %% Setup
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from gsize import config
from gsize.plotting import BLUE, ENV_COLORS, PHYLUM_COLORS, RED, black_axes, save, setup
from gsize.stats import pct

setup()
TAB = config.TABLES
hq = pd.read_csv(TAB / 'analysis_set.tsv.gz', sep='\t', index_col='MOTU')

# %% Figure 1: genome size differs between habitats, but so do the lineages
# (drawn at its printed size, ~12.4 cm wide, so 7-8 pt here = 7-8 pt in print)
HAB_ORDER = ['Marine: surface', 'Marine: deep', 'Marine: coastal', 'Marine: sediment', 'Marine: other',
             'Freshwater: lake', 'Freshwater: sediment', 'Soil', 'Plant-associated',
             'Wastewater/sewage', 'Built environment',
             'Animal: pig gut', 'Animal: ruminant feces', 'Animal: rumen', 'Animal: bird gut',
             'Animal: other mammal', 'Human: gut', 'Human: oral', 'Human: skin']
LABEL = {'Marine: surface': 'Surface', 'Marine: deep': 'Deep', 'Marine: coastal': 'Coastal',
         'Marine: sediment': 'Sediment', 'Marine: other': 'Other',
         'Freshwater: lake': 'Lake', 'Freshwater: sediment': 'Sediment',
         'Soil': 'Soil', 'Plant-associated': 'Plant', 'Wastewater/sewage': 'Sewage',
         'Built environment': 'Built env.', 'Animal: pig gut': 'Pig gut',
         'Animal: ruminant feces': 'Ruminant\nfeces', 'Animal: rumen': 'Rumen',
         'Animal: bird gut': 'Bird gut', 'Animal: other mammal': 'Other\nmammal',
         'Human: gut': 'Gut', 'Human: oral': 'Mouth', 'Human: skin': 'Skin'}
habs = [h for h in HAB_ORDER if h in set(hq['main_habitat'])]
hab_env = hq.groupby('main_habitat')['broad_env'].first()
x = np.arange(len(habs))

with plt.rc_context({'font.size': 8, 'axes.edgecolor': 'black', 'axes.linewidth': 0.8}):
    fig, (axA, axB) = plt.subplots(2, 1, figsize=(4.9, 3.8), sharex=True,
                                   gridspec_kw={'height_ratios': [1.25, 1], 'hspace': 0.08})
    # A: box plots (box = middle 50%, line = median, whiskers = 1.5 x box height)
    data = [hq.loc[hq['main_habitat'] == h, 'genome_size_mb'].to_numpy() for h in habs]
    bp = axA.boxplot(data, positions=x, widths=0.62, showfliers=False, patch_artist=True,
                     medianprops={'color': 'black', 'lw': 1.3},
                     whiskerprops={'lw': 0.8}, capprops={'lw': 0.8}, boxprops={'lw': 0.8})
    for patch, h in zip(bp['boxes'], habs):
        patch.set_facecolor(ENV_COLORS[hab_env[h]])
        patch.set_alpha(0.75)
        patch.set_edgecolor('black')
    for i, d in enumerate(data):                               # number of mOTUs above each box
        axA.text(i, 9.4, f'{len(d):,}', ha='center', va='bottom', fontsize=6.5, rotation=90, color='#333333')
    axA.set_ylim(0, 11.2)
    axA.set_yticks([0, 2, 4, 6, 8])
    axA.set_ylabel('Genome size (Mb)')
    axA.grid(axis='y', color='#e5e5e5', lw=0.6)
    axA.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=ENV_COLORS[e], alpha=0.75, ec='black', lw=0.6) for e in ENV_COLORS]
    axA.legend(handles, list(ENV_COLORS), ncol=6, loc='upper center', bbox_to_anchor=(0.5, 1.13),
               frameon=False, fontsize=7, handlelength=1.0, columnspacing=0.8, handletextpad=0.4)
    axA.text(-0.13, 1.02, 'A', transform=axA.transAxes, fontsize=11, weight='bold')

    # B: share of the 8 most common phyla (rest = 'other')
    top = [p for p in PHYLUM_COLORS if p != 'other']
    phylum = hq['phylum'].where(hq['phylum'].isin(top), 'other')
    comp = pd.crosstab(hq['main_habitat'], phylum, normalize='index').loc[habs] * 100
    comp = comp[[p for p in PHYLUM_COLORS if p in comp.columns]]
    bottom = np.zeros(len(habs))
    for p in comp.columns:
        axB.bar(x, comp[p], bottom=bottom, width=0.75, color=PHYLUM_COLORS[p], label=p,
                edgecolor='white', linewidth=0.4)
        bottom += comp[p].to_numpy()
    axB.set_ylim(0, 100)
    axB.set_ylabel('Share of mOTUs (%)')
    axB.legend(ncol=3, loc='upper center', bbox_to_anchor=(0.45, -0.42), frameon=False, fontsize=7,
               handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
    axB.text(-0.13, 1.02, 'B', transform=axB.transAxes, fontsize=11, weight='bold')
    axB.set_xticks(x)
    axB.set_xticklabels([LABEL[h] for h in habs], rotation=90, fontsize=7.5)
    for lab, h in zip(axB.get_xticklabels(), habs):              # labels coloured by environment
        lab.set_color(ENV_COLORS[hab_env[h]])
    axB.set_xlim(-0.6, len(habs) - 0.4)
    save(fig, 'fig1_habitats', dpi=600)

# %% Figure 2a: H1 by taxonomic rank (95% bootstrap CI)
RANKS = ['phylum', 'class', 'order', 'family', 'genus']
res = pd.read_csv(TAB / 'h1_by_rank.tsv', sep='\t', index_col=0)
fig, ax = plt.subplots(figsize=(7.5, 5.2))
xs = np.arange(len(RANKS))
v = res.loc[RANKS, 'honest_R2'].to_numpy()
ax.errorbar(xs, v, yerr=[v - res.loc[RANKS, 'ci_low'], res.loc[RANKS, 'ci_high'] - v], fmt='o-',
            color='black', ms=10, lw=2.5, capsize=4, elinewidth=1.5, zorder=3)
for xi, val in zip(xs, v):
    ax.text(xi + 0.12, val - 0.065, f'{val:.2f}', fontsize=15, ha='left', va='center')
nn = res.loc['nearest relative', 'honest_R2']
ax.axhline(nn, color=RED, lw=2, ls='--', zorder=2)
ax.text(-0.15, nn + 0.035, f'closest relative on the tree: R² = {nn:.2f}', color=RED, fontsize=14,
        ha='left', va='bottom')
ax.text(4.25, 0.03, f'n = {len(hq):,}', fontsize=14, ha='right', va='bottom', color='#333333')
ax.set_xticks(xs)
ax.set_xticklabels([r.capitalize() for r in RANKS], fontsize=17)
ax.set_xlim(-0.35, 4.35)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis='y', labelsize=15)
ax.set_ylabel('Variance explained (R²)', fontsize=18)
ax.set_xlabel('Taxonomic rank of the relatives', fontsize=18)
black_axes(ax)
fig.tight_layout()
save(fig, 'fig2a_h1_by_rank')

# %% Figure 2b: H1 by distance to the closest relative (95% bootstrap CI)
bd = pd.read_csv(TAB / 'h1_by_distance.tsv', sep='\t', index_col=0)
fig, ax = plt.subplots(figsize=(8, 5.4))
xs = np.arange(len(bd))
v = bd['R2'].to_numpy()
ax.bar(xs, v, width=0.65, color='#a9c4e8', edgecolor='black', linewidth=1.3, zorder=2)
ax.errorbar(xs, v, yerr=[v - bd['ci_low'], bd['ci_high'] - v], fmt='none', ecolor='black',
            elinewidth=1.5, capsize=5, capthick=1.5, zorder=3)
for xi, (val, hi) in enumerate(zip(v, bd['ci_high'])):
    ax.text(xi, max(hi, 0) + 0.03, f'{val:.2f}', ha='center', va='bottom', fontsize=15)
ax.axhline(0, color='black', lw=1.2, zorder=1)
ax.set_xticks(xs)
ax.set_xticklabels(bd.index, fontsize=16)
ax.set_xlabel('Distance to the closest relative (substitutions per site)', fontsize=17, labelpad=8)
ax.set_ylabel('Variance explained (R²)', fontsize=18)
ax.set_ylim(-0.4, 1.05)
ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis='y', labelsize=15)
black_axes(ax)
ax.tick_params(axis='x', length=0)
ax.spines['bottom'].set_visible(False)          # the 0-line is the reference
fig.tight_layout()
save(fig, 'fig2b_h1_by_distance')

# %% Figure 3: H2a, 6 key contrasts as a path all mOTUs -> within family -> within genus
h2a = pd.read_csv(TAB / 'h2a_contrasts.tsv', sep='\t', index_col=0)
GROUPS = [('Ocean', [('Ocean: deep vs surface', 'Deep vs surface'),
                     ('Freshwater (lake) vs marine surface', 'Freshwater vs marine')]),
          ('Soil & sediment', [('Soil vs freshwater (lake)', 'Soil vs freshwater'),
                               ('Marine sediment vs surface water', 'Sediment vs surface water')]),
          ('Hosts', [('Human: oral vs gut', 'Mouth vs gut'),
                     ('Gut: pig vs human', 'Pig gut vs human gut')])]
rows, headers, y = [], [], 0.0                  # y position: a header per group, then its rows
for g, items in GROUPS:
    headers.append((g, y))
    y += 0.8
    for key, lab in items:
        rows.append((key, lab, y))
        y += 1.0
    y += 0.3
Y_MAX = y


def est(key, level):
    r = h2a.loc[key]
    return pct(r[f'{level}_beta']), pct(r[f'{level}_lo']), pct(r[f'{level}_hi'])


with plt.rc_context({'font.size': 13}):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    DY = {'naive': -0.27, 'family': 0.0, 'genus': 0.27}      # small vertical steps along the path
    for key, lab, y in rows:
        pts = {lvl: est(key, lvl) for lvl in DY}
        for a, b in [('naive', 'family'), ('family', 'genus')]:
            ax.annotate('', xy=(pts[b][0], y + DY[b]), xytext=(pts[a][0], y + DY[a]),
                        arrowprops=dict(arrowstyle='-|>', color='#555555', lw=1.3,
                                        shrinkA=6, shrinkB=6, mutation_scale=12))
        for lvl, col, mk in [('family', RED, 'o'), ('genus', BLUE, 's')]:
            v, lo, hi = pts[lvl]
            ax.errorbar(v, y + DY[lvl], xerr=[[v - lo], [hi - v]], fmt=mk, color=col, mfc=col,
                        ms=8, capsize=3, lw=1.4, zorder=3)
        ax.plot(pts['naive'][0], y + DY['naive'], 'o', color='#9a9a9a', mfc='white', ms=8.5, zorder=3)
    ax.axvline(0, color='black', lw=1.6)
    for g, yh in headers:
        ax.text(-0.01, yh, g, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=13, weight='bold')
    ax.set_yticks([r[2] for r in rows])
    ax.set_yticklabels([r[1] for r in rows], fontsize=13)
    ax.set_ylim(Y_MAX - 0.2, -0.6)
    ax.set_xlabel('Genome size difference (%, 95% CI)', fontsize=13)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=12, direction='out')
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color='#efefef', lw=0.7)
    ax.set_axisbelow(True)
    for txt, dx, ha in [('← first habitat smaller', -8, 'right'), ('first habitat larger →', 8, 'left')]:
        ax.annotate(txt, xy=(0, 0), xycoords=('data', 'axes fraction'), xytext=(dx, -46),
                    textcoords='offset points', ha=ha, va='top', fontsize=12, color='#444444')
    legend = [Line2D([], [], marker='o', ls='', color='#9a9a9a', mfc='white', ms=9, label='all mOTUs'),
              Line2D([], [], marker='o', ls='', color=RED, ms=9, label='within family'),
              Line2D([], [], marker='s', ls='', color=BLUE, ms=9, label='within genus')]
    ax.legend(handles=legend, loc='lower right', fontsize=12, frameon=True, framealpha=1,
              edgecolor='black', fancybox=False, handletextpad=0.3)
    fig.tight_layout()
    save(fig, 'fig3_h2a_contrasts')

# %% Figure 4a: H2b, partners vs sizes shuffled within ever tighter groups
coh = pd.read_csv(TAB / 'h2b_coherence.tsv', sep='\t', index_col=0)
env = pd.read_csv(TAB / 'subhabitats.tsv', sep='\t', index_col=0)['broad_env']


def null_range(row, rank):
    """Approximate 95% range of the 200 shuffles in % (from the stored z-score):
    null SD / null mean = effect / |z|  ->  half-width = 1.96 * (1 - effect) * SD / mean."""
    e = row[f'{rank}_effect_pct'] / 100
    return 1.96 * (1 - e) * abs(e / row[f'{rank}_z']) * 100


pooled = coh.loc['ALL habitats pooled']
STEPS = [('all', 'none'), ('family', 'family'), ('genus', 'genus'), ('genus_x_mag', 'genus\n+ MAG')]
vals = [pooled[f'{r}_effect_pct'] for r, _ in STEPS]
errs = [null_range(pooled, r) for r, _ in STEPS]
fig, ax = plt.subplots(figsize=(6.2, 5.4))
xs = np.arange(len(STEPS))
ax.bar(xs, vals, width=0.65, color=['white', 'white', BLUE, BLUE], edgecolor='black', linewidth=1.4, zorder=2)
ax.errorbar(xs, vals, yerr=errs, fmt='none', ecolor='black', elinewidth=1.4, capsize=5, capthick=1.4, zorder=3)
for xi, v, e in zip(xs, vals, errs):
    ax.text(xi, v + e + 0.6, f'{v:.1f}%', ha='center', va='bottom', fontsize=16)
ax.set_xticks(xs)
ax.set_xticklabels([l for _, l in STEPS], fontsize=16)
ax.set_xlabel('Genome sizes shuffled within …', fontsize=17)
ax.set_ylabel('Partners more similar in size (%)', fontsize=17)
ax.set_ylim(0, max(vals) * 1.18)
ax.tick_params(axis='y', labelsize=15)
black_axes(ax)
fig.tight_layout()
save(fig, 'fig4a_h2b_shuffles')

# %% Figure 4b: H2b per habitat, strictest shuffle (habitats with < 20,000 pairs left out)
h = coh.drop(index='ALL habitats pooled')
h = h[h['genus_x_mag_n_pairs'] >= 20000].sort_values('genus_x_mag_effect_pct')
fig, ax = plt.subplots(figsize=(7.4, 6.6))
ys = np.arange(len(h))
for y, (hab, r) in zip(ys, h.iterrows()):
    col = ENV_COLORS[env[hab]]
    sig = r['genus_x_mag_q'] < 0.05                          # filled = significant (BH q < 0.05)
    ax.barh(y, r['genus_x_mag_effect_pct'], height=0.7, color=col if sig else 'white',
            edgecolor='black' if sig else col, linewidth=1.3 if sig else 2, zorder=2)
ax.axvline(0, color='black', lw=1.6, zorder=3)
ax.set_yticks(ys)
ax.set_yticklabels([s.replace('Wastewater/sewage', 'Sewage') for s in h.index], fontsize=14)
ax.tick_params(axis='x', labelsize=14)
ax.set_xlabel('Partners more similar in size than\nwithin same genus + MAG status (%)', fontsize=15)
black_axes(ax)
ax.spines['left'].set_visible(False)
ax.tick_params(axis='y', length=0)
handles = [Patch(facecolor=ENV_COLORS[e], edgecolor='black', label=e) for e in
           ['Human', 'Animal', 'Terrestrial', 'Anthropogenic', 'Freshwater', 'Marine']]
handles += [Patch(facecolor='white', edgecolor='#555555', linewidth=2, label='not significant')]
ax.legend(handles=handles, loc='lower right', fontsize=12, frameon=True, framealpha=1, edgecolor='black',
          fancybox=False)
fig.tight_layout()
save(fig, 'fig4b_h2b_by_habitat')


# %% Figures 5a / 5b: H3, R² of the three forests (95% bootstrap CI over held-out groups)
def h3_figure(ci_file, name):
    ci = pd.read_csv(TAB / ci_file, sep='\t')
    models = [('rf_relatives', 'relatives only', RED), ('rf_ecology', 'ecology only', BLUE),
              ('rf_combined', 'relatives + ecology', 'black')]
    levels = ['genus', 'family', 'order']
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    xs = np.arange(3)
    # end labels at the last value, pushed apart (>= 0.075) so they never overlap
    last = {m: ci[(ci['model'] == m) & (ci['level'] == 'order')]['R2'].iloc[0] for m, _, _ in models}
    label_y, prev = {}, -np.inf
    for v_end, m in sorted((v, m) for m, v in last.items()):
        label_y[m] = max(v_end, prev + 0.075)
        prev = label_y[m]
    for k, (m, lab, c) in enumerate(models):
        d = ci[ci['model'] == m].set_index('level').loc[levels]
        v = d['R2'].to_numpy()
        ax.errorbar(xs + (k - 1) * 0.07, v, yerr=[v - d['ci_low'], d['ci_high'] - v], fmt='o-', color=c,
                    ms=10, lw=2.6, capsize=5, elinewidth=1.6, capthick=1.6, zorder=3)
        ax.text(2.2, label_y[m], lab, color=c, fontsize=16, va='center', weight='bold')
    ax.plot([-0.3, 2.3], [0, 0], color='black', lw=1.2, ls='--', zorder=1)
    ax.text(-0.25, -0.03, 'guessing the average', fontsize=13, va='top', color='#444444')
    ax.set_xticks(xs)
    ax.set_xticklabels(['New genus', 'New family', 'New order'], fontsize=17)
    ax.set_xlim(-0.3, 3.05)
    ax.set_ylim(min(-0.3, ci['ci_low'].min() - 0.05), 0.85)
    ax.set_yticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(axis='y', labelsize=15)
    ax.set_xlabel('Hidden lineage  (relatives further away →)', fontsize=17, labelpad=8)
    ax.set_ylabel('Variance explained (R²)', fontsize=18)
    black_axes(ax)
    ax.spines['bottom'].set_bounds(-0.3, 2.3)      # axis line stops before the labels
    fig.tight_layout()
    save(fig, name)


h3_figure('h3_model_ci.tsv', 'fig5a_h3_prediction')
h3_figure('h3_sensitivity_model_ci.tsv', 'fig5b_h3_sensitivity')

# %% Figure 6: robustness traffic-light table
tab = pd.read_csv(TAB / 'robustness.tsv', sep='\t', index_col=0)
ROWS = [('Genome size is inherited (genus R²)', 'H1 genus R²', '{:.2f}'),
        ('Soil > freshwater relatives', 'H2a Soil vs freshwater', '{:+.0f}%'),
        ('Mouth < gut relatives', 'H2a Mouth vs human gut', '{:+.0f}%'),
        ('Pig gut < human-gut relatives', 'H2a Pig vs human gut', '{:+.0f}%'),
        ('Partners similar beyond relatedness', 'H2b beyond genus×MAG (%)', '{:+.1f}%'),
        ('Ecology adds to relatives (new genus)', 'H3 genus: combined - relatives', '{:+.2f}'),
        ('Ecology adds to relatives (new family)', 'H3 family: combined - relatives', '{:+.2f}'),
        ('Ecology adds to relatives (new order)', 'H3 order: combined - relatives', '{:+.2f}'),
        ('Ecology alone > relatives (new order)', 'H3 order: ecology - relatives', '{:+.2f}')]
VERSIONS = [('main', 'Main'), ('no largest study / habitat', 'No largest\nstudy'),
            ('MAGs only', 'MAGs\nonly'), ('RefSeq isolates only', 'Isolates\nonly'),
            ('strict QC (≥95 / <2)', 'Strict\nQC'), ('loose QC (≥80 / <5)', 'Loose\nQC'),
            ('no SAR11', 'No\nSAR11')]
GREEN, GREY, PINK = '#a6d96a', '#d9d9d9', '#f4a582'


def status(col, ver):
    """green = 95% interval excludes 0 (same sign as main), grey = includes 0, pink = opposite sign."""
    v = tab.loc[ver, col]
    if col == 'H1 genus R²':                       # no interval: "holds" = R² stays high
        return GREEN if v > 0.5 else GREY
    lo, hi = tab.loc[ver, col + ' lo'], tab.loc[ver, col + ' hi']
    if lo <= 0 <= hi:
        return GREY
    return GREEN if np.sign(v) == np.sign(tab.loc['main', col]) else PINK


fig, ax = plt.subplots(figsize=(8.8, 4.6))
nr, nc = len(ROWS), len(VERSIONS)
for i, (lab, col, fmt) in enumerate(ROWS):
    for j, (ver, _) in enumerate(VERSIONS):
        ax.add_patch(Rectangle((j, i), 1, 1, facecolor=status(col, ver), edgecolor='white', lw=2))
        ax.text(j + 0.5, i + 0.5, fmt.format(tab.loc[ver, col]), ha='center', va='center', fontsize=9.5)
ax.set_xlim(0, nc)
ax.set_ylim(nr, 0)
ax.set_xticks(np.arange(nc) + 0.5)
ax.set_xticklabels([v for _, v in VERSIONS], fontsize=9.5)
ax.xaxis.tick_top()
ax.set_yticks(np.arange(nr) + 0.5)
ax.set_yticklabels([r for r, _, _ in ROWS], fontsize=10)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
for k, (c, txt) in enumerate([(GREEN, 'holds (95% interval excludes 0)'), (GREY, 'interval includes 0'),
                              (PINK, 'opposite direction')]):
    ax.add_patch(Rectangle((k * 2.45, nr + 0.25), 0.3, 0.3, facecolor=c, clip_on=False))
    ax.text(k * 2.45 + 0.4, nr + 0.4, txt, va='center', fontsize=8.5)
fig.tight_layout()
save(fig, 'fig6_robustness')
