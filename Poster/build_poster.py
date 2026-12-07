"""Build a measured 40 x 30 inch vector poster from saved benchmark results."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/eeg-spmb-matplotlib')
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/revision'
for name in ['times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf']:
    path = Path('/mnt/c/Windows/Fonts') / name
    if path.exists():
        font_manager.fontManager.addfont(str(path))
plt.rcParams.update({'font.family': 'Times New Roman', 'pdf.fonttype': 42,
                     'font.size': 23, 'axes.labelsize': 24, 'axes.titlesize': 26,
                     'xtick.labelsize': 22, 'ytick.labelsize': 22,
                     'legend.fontsize': 22, 'axes.spines.top': False,
                     'axes.spines.right': False, 'lines.linewidth': 2.5})
WIDTH, HEIGHT = 40, 30
NAVY, TEAL, INK = '#17384e', '#117a7d', '#243541'
COLORS = ['#176788', '#bb6630', '#39845e', '#805e9b', '#a34860']
LABELS = {'chbmit': 'CHB-MIT', 'sleepedf': 'Sleep-EDF', 'hmc': 'HMC', 'cap': 'CAP', 'bdsp': 'BDSP'}


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


class Column:
    """Measure text first, then give each vector plot its share of remaining space."""
    def __init__(self, fig, x, width):
        self.fig, self.x, self.width = fig, x, width
        self.items, self.text_artists, self.plot_bounds = [], [], []

    def text(self, text, size=30, heading=False):
        renderer = self.fig.canvas.get_renderer()
        prop = FontProperties(family='Times New Roman', size=size,
                              weight='bold' if heading else 'normal')
        limit = self.width * self.fig.dpi
        lines, line = [], ''
        for word in text.split():
            candidate = f'{line} {word}'.strip()
            if line and renderer.get_text_width_height_descent(candidate, prop, False)[0] > limit:
                lines.append(line)
                line = word
            else:
                line = candidate
        lines.append(line)
        wrapped = '\n'.join(lines)
        sample = self.fig.text(0, 1, wrapped, fontproperties=prop, va='top', linespacing=1.18)
        box = sample.get_window_extent(renderer)
        h = box.height / self.fig.dpi + (.15 if heading else .04)
        sample.remove()
        self.items.append(('text', h, (wrapped, prop, heading)))

    def plot(self, draw, weight=1, minimum=3):
        self.items.append(('plot', minimum, (draw, weight)))

    def table(self, headers, rows, fractions):
        self.items.append(('table', .58 * (len(rows) + 1) + .12, (headers, rows, fractions)))

    def finish(self):
        top, bottom, gap = 4.05, 1.0, .20
        available = HEIGHT - top - bottom
        fixed = sum(h for kind, h, _ in self.items if kind != 'plot')
        weights = sum(info[1] for kind, _, info in self.items if kind == 'plot')
        plot_space = available - fixed - gap * (len(self.items) - 1)
        assert plot_space > 0, 'Poster text exceeds column height'
        y = top
        for kind, h, info in self.items:
            if kind == 'plot':
                draw, weight = info
                minimum = h
                h = plot_space * weight / weights
                assert h >= minimum
                draw(self.fig, self.x, y, self.width, h)
                self.plot_bounds.append([self.x, y, self.width, h])
            elif kind == 'text':
                wrapped, prop, heading = info
                artist = self.fig.text(self.x / WIDTH, 1 - y / HEIGHT, wrapped,
                                       fontproperties=prop, va='top', color=TEAL if heading else INK,
                                       linespacing=1.18)
                self.text_artists.append(artist)
                if heading:
                    self.fig.lines.append(Line2D([self.x / WIDTH, (self.x + self.width) / WIDTH],
                                                [1 - (y + h - .06) / HEIGHT] * 2,
                                                transform=self.fig.transFigure, color=TEAL, lw=1.5))
            else:
                headers, rows, fractions = info
                axis = self.fig.add_axes([self.x / WIDTH, 1 - (y + h) / HEIGHT,
                                         self.width / WIDTH, h / HEIGHT])
                axis.axis('off')
                table = axis.table(cellText=rows, colLabels=headers, colWidths=fractions,
                                   cellLoc='left', loc='center', bbox=[0, 0, 1, 1])
                table.auto_set_font_size(False)
                table.set_fontsize(27)
                for (row, col), cell in table.get_celld().items():
                    cell.set_edgecolor('white')
                    cell.PAD = .055
                    cell.set_facecolor('#e8f1f2' if row == 0 else ('#f5f7f8' if row % 2 else 'white'))
                    cell.get_text().set_color(TEAL if row == 0 else INK)
                    if row == 0:
                        cell.get_text().set_weight('bold')
            y += h + gap
        assert abs(y - gap - (HEIGHT - bottom)) < 1e-6


def axes_grid(fig, x, top, w, h, rows=1, cols=1, left=.95, right=.18, bottom=.65, upper=.5):
    return fig.add_gridspec(rows, cols, left=(x + left) / WIDTH,
                           right=(x + w - right) / WIDTH,
                           top=1 - (top + upper) / HEIGHT,
                           bottom=1 - (top + h - bottom) / HEIGHT,
                           hspace=.18, wspace=.30)


def context(fig, x, top, w, h):
    rows, req = read('context_sweep.csv'), read('context_requirements.csv')
    grid = axes_grid(fig, x, top, w, h, rows=2)
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    for color, fs in zip(COLORS, [100, 200, 256, 512]):
        a = [r for r in rows if int(r['fs']) == fs and int(r['taps']) == 202 and r['valid_call'] == 'True']
        cs = sorted({float(r['context_s']) for r in a})
        err = [max(float(r['rmse_uv']) for r in a if float(r['context_s']) == c) for c in cs]
        axes[0].plot(cs, np.ma.masked_less_equal(err, 0), 'o-', ms=6, color=color, label=f'{fs} Hz')
    axes[0].axhline(.1, color=INK, ls=':', lw=2, label='0.1 µV target')
    axes[0].set(xlabel='Real context per side (s)', ylabel='Worst center RMSE (µV)', yscale='log')
    axes[0].yaxis.set_major_locator(LogLocator(numticks=5))
    axes[0].legend(ncol=2, loc='upper right')
    for color, taps in zip(COLORS, [52, 202, 402]):
        a = sorted([r for r in req if int(r['taps']) == taps], key=lambda r: int(r['fs']))
        xx = [int(r['fs']) for r in a]
        axes[1].plot(xx, [float(r['call_min_context_s']) for r in a], '--', color=color)
        axes[1].plot(xx, [float(r['smallest_tested_fidelity_context_s']) for r in a], 'o-',
                     ms=7, color=color, label=f'{taps} coefficients')
    axes[1].set(xlabel='Sampling rate (Hz)', ylabel='Required context per side (s)', xticks=[100, 200, 256, 512])
    axes[1].legend(loc='upper right')
    axes[1].yaxis.set_major_locator(MaxNLocator(4))


def pairs(fig, x, top, w, h):
    rows = read('real_fidelity.csv')
    grid = axes_grid(fig, x, top, w, h, cols=5, left=.85, bottom=.6)
    first = None
    for i, (ds, label) in enumerate(LABELS.items()):
        ax = fig.add_subplot(grid[0, i], sharey=first)
        if first is None:
            first = ax
        else:
            ax.tick_params(labelleft=False)
        records, subjects = defaultdict(list), defaultdict(list)
        for r in rows:
            if r['dataset'] == ds and float(r['context_s']) == 2:
                records[(r['subject'], r['recording'])].append([float(r['naive_rmse_uv']), float(r['context_rmse_uv'])])
        for (sub, _), values in records.items():
            subjects[sub].append(np.mean(values, axis=0))
        for values in subjects.values():
            ax.plot([0, 1], np.mean(values, axis=0), 'o-', ms=5, color=COLORS[0], alpha=.65)
        ax.set(title=label, xticks=[0, 1], xticklabels=['Alone', '+2 s'], yscale='log', xlim=(-.2, 1.2))
        ax.set_title(label, fontsize=23)
        ax.tick_params(axis='x', labelsize=21)
    first.set_ylabel('Subject seam RMSE (µV)')
    first.yaxis.set_major_locator(LogLocator(numticks=5))


def edges(fig, x, top, w, h):
    rows = read('edge_error_profiles.csv')
    grid = axes_grid(fig, x, top, w, h, cols=2, upper=.85)
    for i, location in enumerate(['record_start', 'record_end']):
        ax = fig.add_subplot(grid[0, i])
        for color, policy, label in zip(COLORS, ['even_reflection', 'real_one_sided_context'], ['Even reflection', 'Real one-sided context']):
            a = [r for r in rows if r['dataset'] == 'chbmit' and r['location'] == location and r['policy'] == policy]
            ds = sorted({float(r['distance_s']) for r in a})
            yy = [max(1e-10, np.median([float(r['rmse_uv']) for r in a if float(r['distance_s']) == d])) for d in ds]
            ax.plot(ds, yy, 'o-', ms=5, color=color, label=label)
        ax.set(title='Record start' if i == 0 else 'Record end', xlabel='Distance from actual edge (s)', yscale='log', xticks=[0, 2, 4])
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        if i == 0:
            ax.set_ylabel('Median RMSE (µV)')
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center', bbox_to_anchor=((x + w / 2) / WIDTH, 1 - (top + .18) / HEIGHT), ncol=2, frameon=False)


def spectral(fig, x, top, w, h):
    rows = read('spectral_summary.csv')
    ax = fig.add_subplot(axes_grid(fig, x, top, w, h, upper=.9)[0, 0])
    cases = ['interior_tones', 'theta_boundary_7.9Hz', 'alpha_boundary_8.1Hz']
    for i, (est, label, color) in enumerate(zip(['welch', 'welch_pre_hann', 'multitaper', 'multitaper_pre_hann'],
                                              ['Welch', 'Welch + Hann', 'Multitaper', 'MT + Hann'], COLORS)):
        yy = [float(next(r['mean_abs_bias_pp'] for r in rows if r['case'] == case and r['estimator'] == est)) for case in cases]
        ax.bar(np.arange(3) + (i - 1.5) * .18, yy, width=.18, color=color, label=label)
    ax.set(xticks=[0, 1, 2], xticklabels=['Interior tones', '7.9 Hz tone', '8.1 Hz tone'], ylabel='Mean absolute bias (pp)', ylim=(0, 6.5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    fig.legend(*ax.get_legend_handles_labels(), loc='center', bbox_to_anchor=((x + w / 2) / WIDTH, 1 - (top + .24) / HEIGHT), ncol=2, frameon=False)


def stage_times(fig, x, top, w, h):
    metrics = json.loads((OUT / 'reference_viewer_summary.json').read_text())['metrics']
    ax = fig.add_subplot(axes_grid(fig, x, top, w, h, left=2.3, upper=.15)[0, 0])
    keys = ['edf_load_ms', 'filter_ms', 'feature_ms', 'json_ms', 'transfer_ms', 'decode_ms', 'canvas_ms', 'frame_wait_ms']
    labels = ['EDF access', 'Filtering', 'Features', 'JSON encoding', 'Transfer', 'JSON decoding', 'Canvas draw', 'Frame waiting']
    values = [metrics[k]['median'] for k in keys]
    ax.barh(labels[::-1], values[::-1], color=[TEAL if k in ['filter_ms', 'feature_ms'] else COLORS[0] for k in keys][::-1])
    ax.set(xlabel='Stage median (ms); medians are not additive', xlim=(0, 16))
    for i, value in enumerate(values[::-1]):
        ax.text(value + .2, i, f'{value:.2f}', va='center', fontsize=23)


def path(fig, x, top, w, h):
    ax = fig.add_axes([x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT])
    ax.set(xlim=(0, 10), ylim=(0, 3.5))
    ax.axis('off')
    labels = ['EDF read', 'Filter / crop', 'Features', 'JSON / HTTP', 'Decode / draw', '2 frame callbacks']
    for i, label in enumerate(labels):
        col, row = i % 2, i // 2
        xx, yy = col * 5.3, 2.7 - row * 1.05
        ax.add_patch(Rectangle((xx, yy), 4.6, .7, facecolor='#bbdbe0' if i in [1, 2] else '#edf1f4', edgecolor=NAVY, lw=1.5))
        ax.text(xx + 2.3, yy + .35, label, ha='center', va='center', fontsize=25)
        if col == 0:
            ax.annotate('', xy=(5.3, yy + .35), xytext=(4.6, yy + .35), arrowprops={'arrowstyle': '->', 'lw': 2})
        elif row < 2:
            ax.annotate('', xy=(2.3, yy - .35), xytext=(7.6, yy), arrowprops={'arrowstyle': '->', 'lw': 2})
    ax.text(5, .10, 'Client clock: request through the second frame callback', ha='center', fontsize=24)


def main():
    summary = json.loads((OUT / 'data_validation_summary.json').read_text())
    contrasts = {r['dataset']: r for r in read('two_second_subject_contrasts.csv')}
    metrics = json.loads((OUT / 'reference_viewer_summary.json').read_text())['metrics']
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor='white', dpi=80)
    fig.patches.append(Rectangle((0, .89), 1, .11, transform=fig.transFigure, facecolor=NAVY))
    header_y = .45
    for text, size, weight in [
        ('A Runtime Benchmark for', 76, 'bold'),
        ('Real-Time EEG Signal Processing', 76, 'bold'),
        ('S. Roy¹, J. Thomas², S. Darapaneni¹ and A. Barik¹  |  ¹Avinya NeuroTech Pvt Ltd, India  ²Rochester Institute of Technology, USA', 29, 'normal')]:
        artist = fig.text(.025, 1 - header_y / HEIGHT, text, color='white',
                          fontsize=size, weight=weight, va='top')
        header_y += artist.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + .12
    assert header_y < 3.3, 'Poster header exceeds its banner'
    width = (WIDTH - 2 - 1.6) / 3
    columns = [Column(fig, 1 + i * (width + .8), width) for i in range(3)]
    a, b, c = columns
    a.text('1  Real context and call validity', 38, True)
    a.text('Independently filtering each display request creates artificial signal boundaries. We measure the real context needed to match a stated reference, separately from whether the library permits the call.')
    a.plot(context, minimum=8)
    a.text('With 202 coefficients at 512 Hz, 0.09375 s context permits the call but leaves 0.199 µV worst error; 0.25 s is the smallest tested context meeting the 0.1 µV and 1% targets. Dashed curves show call validity and solid curves measured fidelity.', 29)
    a.text('Validated sample and sampling units', 38, True)
    a.table(['Dataset', 'Records', 'Subjects', 'Hz'],
            [[label, summary['included'][ds], summary['subjects'][ds], 100 if ds == 'sleepedf' else 512 if ds == 'cap' else 256] for ds, label in LABELS.items()], [.36, .22, .24, .18])
    a.text('The 53 recordings form 46 dataset-specific subject groups, with repeats averaged within subject. Of 63 candidate files, three invalid BDSP entries, four sleep payload mismatches and three duplicates/prefixes are excluded. Twenty-eight included files match complete release hashes; local prefixes and BDSP excerpts retain provenance limits.', 29)
    a.text('Synthetic tests span four rates, three coefficient counts and twelve nonstationary seeds. The context targets are engineering choices, not clinical thresholds; exact zero errors are omitted from the logarithmic axis.', 28)

    b.text('2  Seam and feature fidelity', 38, True)
    b.text('Two seconds of real context reduces mean seam RMSE from 3.80–23.53 µV to below 0.001 µV, and mean relative-band-power distortion from 1.13–6.17 pp to below 0.001 pp. Each plotted line represents one subject.')
    b.plot(pairs, weight=1.1, minimum=3.4)
    b.table(['Dataset', 'Seam µV', 'Feature pp', 'Holm p'],
            [[label, f'{float(contrasts[ds]["naive_mean"]):.2f}', f'{float(contrasts[ds]["feature_naive_pp"]):.2f}', f'{float(contrasts[ds]["seam_holm_p"]):.5f}'] for ds, label in LABELS.items()], [.30, .23, .25, .22])
    b.text('The table gives independent-window errors and adjusted seam p-values. Subject bootstrap intervals and exact paired sign tests use Holm correction across twenty exploratory contrasts. Sleep-EDF misses 0.05 after adjustment; CAP has two subjects. Annotated checks cover four seizure onsets and ninety sleep epochs, measuring feature agreement rather than detector accuracy.', 29)
    b.text('Record ends and processing policies', 38, True)
    b.plot(edges, weight=1, minimum=3.3)
    b.text('At actual record ends, reflection adds synthetic samples outside the file, while one-sided context retains the reference convention. CHB-MIT errors are summarized in 250 ms bins with a 10⁻¹⁰ µV display floor; agreement does not recover the unknown physiological continuation.', 28)
    b.text('Stateful causal blocks match a one-pass reference; delay compensation preserves one-pass magnitude. Equivalent FIR overlap-add and matched MNE paths reproduce the two-pass reference. Short-input causal fallback is an application choice because SciPy raises a length error.', 29)

    c.text('3  Independent spectral truth', 38, True)
    c.text('All estimates use the same analytical A²/2 powers over twelve phase configurations, including 7.9/8.1 Hz tones beside the theta/alpha boundary.')
    c.plot(spectral, weight=1.1, minimum=3.6)
    c.text('Near-boundary maximum per-band error reaches about 10.5 pp for Welch and 11.9 pp for multitaper. Extra Hann weighting is not uniformly detrimental, so spectral resolution, band integration and estimator settings need to be explicit.', 29)
    c.text('4  Measured request path', 38, True)
    c.text(f'{metrics["client_total_ms"]["median"]:.1f} ms median  |  p95 {metrics["client_total_ms"]["p95"]:.1f} ms  |  max {metrics["client_total_ms"]["max"]:.1f} ms', 38)
    c.plot(stage_times, weight=.95, minimum=3.9)
    c.plot(path, weight=.8, minimum=3.2)
    c.text('Sixty sequential requests follow five warm-ups, with EDF reads on every request. Median EDF access is 13.4 ms and filtering 1.50 ms; two headless Chromium frame callbacks indicate progress rather than physical display latency.', 29)
    c.text('Scope and reproducibility', 38, True)
    c.text('The convenience sample, one CPU, warm caches and HTTP loopback limit transfer to a deployed system. Clinical benefit, remote-cloud performance and concurrent load remain untested. Scripts, manifests and results are in the repository; raw EEG is not redistributed.', 28)
    for column in columns:
        column.finish()
    fig.patches.append(Rectangle((0, 0), 1, .022, transform=fig.transFigure, facecolor='#eef3f5'))
    fig.text(.025, .011, 'IEEE SPMB 2026 | p016 | December 5, 2026 | github.com/Sukalyan2003/eeg-streaming-benchmark', fontsize=22, color=NAVY, va='center')
    fig.text(.975, .011, 'Funding: Avinya NeuroTech Pvt Ltd | AI assistance disclosed in paper and abstract', fontsize=22, color=INK, va='center', ha='right')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for column in columns:
        for artist in column.text_artists:
            box = artist.get_window_extent(renderer)
            assert box.x0 >= column.x * fig.dpi - 1
            assert box.x1 <= (column.x + column.width) * fig.dpi + 1, artist.get_text()
            assert box.y0 >= fig.dpi, artist.get_text()
    fig.savefig(ROOT / 'Poster/poster.pdf', metadata={'Title': 'A Runtime Benchmark for Real-Time EEG Signal Processing'})
    fig.savefig(ROOT / 'Poster/poster_preview.png', dpi=50)
    (ROOT / 'Poster/layout_audit.json').write_text(json.dumps({
        'page_inches': [WIDTH, HEIGHT], 'column_width_inches': width,
        'body_font_points': [28, 30], 'normal_plot_labels_points': 24,
        'columns_fill_to_bottom_inches': 1, 'text_bounds_checked': True,
        'plots': [r for col in columns for r in col.plot_bounds],
        'plot_format': 'native vector axes from saved CSV/JSON; no embedded plot images'
    }, indent=2) + '\n')
    plt.close(fig)
    print('Built measured 40 x 30 inch poster with six native vector plot/diagram blocks.')


if __name__ == '__main__':
    main()
