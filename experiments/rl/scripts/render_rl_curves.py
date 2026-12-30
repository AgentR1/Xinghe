"""Render the measured Xinghe RL archive with Matplotlib 3.10.6."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

OUT = Path(__file__).resolve().parents[1]
INK, MUTED = '#142E48', '#526984'
BLUE, TEAL, ORANGE = '#235DD3', '#008274', '#C65623'
plt.rcParams.update({
    'svg.hashsalt': 'xinghe-rl', 'svg.fonttype': 'none', 'font.family': 'DejaVu Sans',
    'font.size': 11, 'text.color': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
    'axes.titlesize': 12, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.edgecolor': '#C2D0E0', 'ytick.color': MUTED,
    'xtick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'xtick.major.pad': 7, 'ytick.major.pad': 7, 'path.simplify': False,
})


def load(name):
    with (OUT / f'{name}.csv').open() as f:
        return [{k: float(v) for k, v in row.items() if v} for row in csv.DictReader(f)]


def layout(title, subtitle, nrows):
    fig, axes = plt.subplots(nrows, 2, figsize=(12, 2.55*nrows + 1.7))
    h = fig.get_figheight()
    fig.subplots_adjust(left=.083, right=.968, bottom=.69/h, top=1-1.59/h, wspace=.23, hspace=.55)
    fig.text(.035, 1-.36/h, title, size=19, weight='bold')
    fig.text(.035, 1-.69/h, subtitle, size=11.5, color=MUTED)
    fig.text(.035, .16/h, 'XINGHE-X1-4B     /     RL ARCHIVE', size=9, weight='bold', color=MUTED)
    fig.text(.968, .16/h, 'Horizontal axis: training steps    ·    Raw observations, no smoothing',
             ha='right', size=9.5, color=MUTED)
    return fig, axes


def panel(ax, title, ticks, y_ticks, percent=False):
    ax.set_title(title, loc='left', pad=11)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#E0E8F0', lw=.85)
    ax.set_xticks(ticks)
    ax.set_yticks(y_ticks)
    ax.set_xlim(-ticks[-1]*.012, ticks[-1]*1.012)
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}%' if percent else '{x:,g}'))


def trace(ax, rows, key, color, percent=False, highlight=None):
    points = [(r['step'], r[key]*(100 if percent else 1)) for r in rows if key in r]
    dense = key in ('train_score', 'response_length')
    ax.plot(*zip(*points), color=color, lw=1.05 if dense else 2.1,
            marker=None if dense else 'o', ms=4.6, mec='white', mew=.6)
    if highlight is not None:
        ax.axvline(highlight, ls=(0, (3, 3)), color=MUTED, lw=1, zorder=1.7)
        ax.scatter(highlight, dict(points)[highlight], s=72, color=color, edgecolor='white', lw=1.5, zorder=4)


def save(fig, name):
    fig.savefig(OUT / f'{name}.svg', metadata={'Date': None, 'Title': fig.texts[0].get_text(),
                                             'Description': fig.texts[1].get_text()})
    plt.close(fig)
    path = OUT / f'{name}.svg'
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')


def reasoning():
    grpo, ppo, cge = map(load, ['grpo', 'ppo', 'cge-grpo'])
    fig, axes = layout('SciKnowEval   /   Reasoning RL',
        'Left: training from Qwen3.5-4B.    Right: continuation from GRPO 101, with step numbers reset.', 3)
    for x, c, label in [(.083, BLUE, 'GRPO'), (.215, ORANGE, 'PPO'), (.575, TEAL, 'CGE-GRPO    ·    selected at step 100')]:
        fig.text(x, .889, '━  '+label, color=c, size=11, weight='bold')
    for i, (key, title, yt) in enumerate([
        ('train_score', 'Training batch score', [.4, .6, .8, 1]),
        ('response_length', 'Mean training response length (tokens)', [0, 2048, 4096, 6144, 8192]),
        ('ske_reward', 'Validation reward  ·  32 questions × 16', [.45, .5, .55, .6, .65, .7])
    ]):
        left, right = axes[i]
        panel(left, title, [0, 50, 101, 150, 200, 250, 303], yt)
        panel(right, title, [0, 50, 100, 150, 200], yt)
        trace(left, grpo, key, BLUE)
        trace(left, ppo, key, ORANGE)
        trace(right, cge, key, TEAL, highlight=100)
        padding = .05*(yt[-1]-yt[0])
        for ax in left, right:
            ax.set_ylim(yt[0]-padding, yt[-1]+padding)
    save(fig, 'reasoning')


def multi_task(joint):
    name = 'joint' if joint else 'scienceworld'
    rows = load(name)
    if joint:
        title = 'SciKnowEval + ScienceWorld   /   Joint GRPO'
        desc = '32 questions and 89 easy episodes per check, one rollout each.   Final checkpoint: step 509.'
        ticks = [0, 100, 200, 300, 400, 509]
        fourth = ('ske_accuracy', 'SciKnowEval accuracy (%)', [40, 50, 60, 70], BLUE)
    else:
        title = 'ScienceWorld   /   Agentic GRPO'
        desc = 'Initialized from SFT step 20.   Validation on 89 easy episodes.   Selected checkpoint: step 425.'
        ticks = [0, 100, 200, 300, 400, 449]
        fourth = ('world_invalid_actions', 'Invalid actions per episode', [0, 1, 2, 3], ORANGE)
    fig, axes = layout(title, desc, 2)
    for ax, (key, label, yt, color) in zip(axes.flat, [
        ('train_score', 'Training batch score', [.3, .5, .7, .9] if joint else [-.4, 0, .4, .8, 1.2], BLUE),
        ('world_success', 'ScienceWorld success (%)', [0, 20, 40, 60], TEAL),
        ('world_score', 'ScienceWorld raw score', [0, 20, 40, 60, 80], TEAL),
        fourth,
    ]):
        pct = key in ('world_success', 'ske_accuracy')
        panel(ax, label, ticks, yt, pct)
        trace(ax, rows, key, color, pct, 509 if joint else 425)
        pad = .08*(yt[-1]-yt[0])
        ax.set_ylim(min(ax.get_ylim()[0], yt[0]-pad), max(ax.get_ylim()[1], yt[-1]+pad))
    save(fig, name)


if __name__ == '__main__':
    reasoning()
    multi_task(False)
    multi_task(True)
