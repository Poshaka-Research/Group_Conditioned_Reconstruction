"""Figure for the extended study: conditioning gain (conditioned minus blind NDCG@20) by corpus and model stage.

Every plotted value is read from a results file and written to the figure's numbers file. Bars show the range over splits
(min to max), not a confidence interval; splits of one corpus overlap except where stated in the results files.
"""
from __future__ import annotations
import glob
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; O = ROOT / 'output'
DEST = ROOT / 'docs/GCRE_EXTENDED_STUDY_2026-11-16/figures'
read = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
# palette validated with the dataviz skill (light surface): blue, orange, aqua; shapes differ so identity is not colour-alone
STAGES = {'linear': ('Linear model', '#2a78d6', 'o'), 'set': ('Set model (neural)', '#eb6834', 's'), 'full': ('Complete GCRE', '#1baf7a', 'D')}


def stat(vals, src):
    v = np.array(vals, float); return dict(mean=float(v.mean()), lo=float(v.min()), hi=float(v.max()), n=int(len(v)), source=str(src))


def collect():
    rows = []
    ax = O / 'gcre_axis_external_20261115'
    def axis_lin(name):
        fs = sorted(glob.glob(str(ax / name / 'seed*.json'))); return stat([read(f)['contrasts']['C1_conditioned_minus_blind']['delta'] for f in fs], ax / name / 'seed*.json')
    st = sorted(glob.glob(str(O / 'gcre_set_transformer_20261115/s*/results.json')))
    comp = read(O / 'gcre_partitions_20261115/comparison.json')['summary']['primary_conditioned_minus_blind']
    rows.append(('IndicRecipeNutri\n10 cuisines', dict(linear=axis_lin('cuisine10'),
                 set=stat([read(f)['contrasts']['set_conditioned_minus_set_blind']['delta'] for f in st], 'gcre_set_transformer_20261115/s*/results.json'),
                 full=dict(mean=comp['mean'], lo=comp['min'], hi=comp['max'], n=5, source='gcre_partitions_20261115/comparison.json'))))
    def e4(name):
        fs = sorted(glob.glob(str(O / f'gcre_set_extensions_20261116/e4_{name}/s*/results.json')))
        return stat([read(f)['contrasts']['E4a_id_minus_blind']['delta'] for f in fs], f'gcre_set_extensions_20261116/e4_{name}/s*/results.json')
    rows.append(('IndicRecipeNutri\n14 regions', dict(linear=axis_lin('region14'), set=e4('region14'))))
    rows.append(('Yummly\n20 cuisines (external)', dict(linear=axis_lin('yummly'), set=e4('yummly'))))
    fc = [read(f) for f in sorted(glob.glob(str(O / 'gcre_foodcom_external_20261116/s*/results.json')))]
    rows.append(('Food.com\n14 cuisines (external)', dict(linear=stat([r['contrasts']['C1_conditioned_minus_blind']['delta'] for r in fc], 'gcre_foodcom_external_20261116/s*/results.json'),
                                                           set=stat([r['contrasts']['C3_set_id_minus_set_blind']['delta'] for r in fc], 'gcre_foodcom_external_20261116/s*/results.json'))))
    cd = [read(f) for f in sorted(glob.glob(str(O / 'gcre_confirm_culinarydb_20261116/s*/results.json')))]
    rows.append(('CulinaryDB\n14 cuisines (external)', dict(linear=stat([r['contrasts']['linear_cond_minus_blind']['delta'] for r in cd], 'gcre_confirm_culinarydb_20261116/s*/results.json'),
                                                             set=stat([r['contrasts']['set_cond_minus_blind']['delta'] for r in cd], 'gcre_confirm_culinarydb_20261116/s*/results.json'))))
    sv = read(O / 'gcre_survey_controls_20261115/summary.json')
    for ds, label in (('nnmb', 'NNMB survey\n8 states'), ('nhanes', 'NHANES survey\n5 demographic groups')):
        rows.append((label, dict(full=stat([p['contrasts']['conditioned_minus_blind']['delta'] for p in sv[ds]['per_split']], 'gcre_survey_controls_20261115/summary.json'))))
    return rows


def main():
    rows = collect(); DEST.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
    fig, axp = plt.subplots(figsize=(7.2, 5.0), dpi=300); fig.patch.set_facecolor('#fcfcfb'); axp.set_facecolor('#fcfcfb')
    n = len(rows); seen = set()
    for i, (label, d) in enumerate(rows):
        y0 = n - 1 - i; present = [k for k in ('linear', 'set', 'full') if k in d]
        off = {k: (0.24 * ((len(present) - 1) / 2 - j)) for j, k in enumerate(present)}      # centred within the row
        for stage in present:
            s = d[stage]; name, col, mk = STAGES[stage]; y = y0 + off[stage]
            axp.plot([s['lo'], s['hi']], [y, y], color=col, lw=2, solid_capstyle='round', zorder=2)
            axp.plot(s['mean'], y, mk, color=col, ms=6.5, mec='#fcfcfb', mew=1.2, zorder=3, label=name if stage not in seen else None); seen.add(stage)
            axp.text(s['hi'] + 0.0012, y, f"+{s['mean']:.3f}", va='center', ha='left', color='#52514e', fontsize=8)
    axp.axvline(0, color='#52514e', lw=0.8, zorder=1)
    axp.set_yticks(range(n)); axp.set_yticklabels([r[0] for r in rows][::-1], color='#0b0b0b'); axp.set_ylim(-0.6, n - 0.4)
    axp.set_xlim(-0.002, 0.066); axp.set_xlabel('Gain in group-macro NDCG@20 from supplying the group label (conditioned − blind)', color='#52514e')
    axp.xaxis.grid(True, color='#e4e3df', lw=0.6); axp.set_axisbelow(True)
    for sp in ('top', 'right', 'left'):
        axp.spines[sp].set_visible(False)
    axp.spines['bottom'].set_color('#c3c2b7'); axp.tick_params(axis='both', length=0, colors='#52514e')
    h, l = axp.get_legend_handles_labels(); order = [l.index(STAGES[k][0]) for k in ('linear', 'set', 'full')]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc='lower center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.045))
    fig.text(0.5, 0.012, 'Marker: mean over splits. Bar: range over splits (not a confidence interval).', ha='center', fontsize=7.5, color='#52514e')
    axp.set_title('The group label helps on every corpus and at every model stage', loc='left', fontsize=10.5, color='#0b0b0b', pad=10)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(DEST / 'fig_conditioning_gain.png', facecolor=fig.get_facecolor()); fig.savefig(DEST / 'fig_conditioning_gain.pdf', facecolor=fig.get_facecolor())
    (DEST / 'fig_conditioning_gain_numbers.json').write_text(json.dumps([dict(corpus=l.replace('\n', ', '), **d) for l, d in rows], indent=2), encoding='utf-8')
    for l, d in rows:
        print(l.replace('\n', ', '), {k: (round(v['mean'], 4), round(v['lo'], 4), round(v['hi'], 4), v['n']) for k, v in d.items()})


if __name__ == '__main__':
    main()
