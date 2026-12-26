"""보고서 그림."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from config import RES
from experiment import EQUAL_NAME, FACTOR_NAME, MARKET_NAME

BACKGROUND, INK, MUTED = '#fcfcfb', '#0b0b0b', '#52514e'
AXIS, GRID, ZERO_LINE = '#c3c2b7', '#e1e0d9', '#898781'
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'

LINE_COLORS = {MARKET_NAME: BLUE, EQUAL_NAME: ORANGE, FACTOR_NAME: AQUA, '릿지': VIOLET}
SHARPE_LABELS = {
    MARKET_NAME: MARKET_NAME,
    EQUAL_NAME: EQUAL_NAME,
    FACTOR_NAME: FACTOR_NAME,
    '단일: value': '가치만',
    '단일: quality': '퀄리티만',
    '단일: momentum': '모멘텀만',
    '단일: lowvol': '저변동성만',
    '단일: size': '규모만',
}

plt.rcParams.update({
    'font.family': 'Malgun Gothic', 'font.size': 10, 'axes.unicode_minus': False,
    'figure.facecolor': BACKGROUND, 'axes.facecolor': BACKGROUND, 'axes.edgecolor': AXIS,
    'text.color': INK, 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
})


def draw_nav(ax, file_name, title, ticks, tick_months, legend_position):
    nav = pd.read_csv(RES / file_name, index_col=0)
    nav.index = pd.to_datetime(nav.index.astype(str))
    for name, color in LINE_COLORS.items():
        if name in nav:
            line = nav[name].dropna()
            ax.plot(line.index, line / line.iloc[0], color=color, lw=2, label=name)
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_yscale('log')
    ax.set_yticks(ticks, [f'{tick:g}' for tick in ticks])
    ax.minorticks_off()
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=tick_months))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc=legend_position)


def nav_figure():
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    draw_nav(left, 'valid_nav.csv', '검증 구간 2021-02~2024-12',
             ticks=[.6, .7, .8, .9, 1, 1.1, 1.2], tick_months=(1,), legend_position='lower left')
    draw_nav(right, 'final_nav.csv', '최종 시험 2025-01~2026-11',
             ticks=[.8, 1, 1.5, 2, 3, 4, 5], tick_months=(1, 7), legend_position='upper left')
    left.set_ylabel('첫 매매일 = 1 (로그 눈금, 비용 차감)')
    figure.tight_layout()
    figure.savefig(RES / 'fig_nav.png', dpi=160)
    plt.close(figure)


def draw_points(ax, values, color, label, offset, align):
    rows = range(len(values))[::-1]
    ax.scatter(values, rows, s=70, color=color, edgecolor=BACKGROUND, lw=2, zorder=2, label=label)
    for value, row in zip(values, rows):
        ax.annotate(f'{value:.2f}', (value, row), (offset, 0), textcoords='offset points',
                    ha=align, va='center', fontsize=9, color=MUTED)


def sharpe_figure():
    valid, final = (pd.read_csv(RES / name, index_col=0).샤프[list(SHARPE_LABELS)]
                    for name in ('valid_summary.csv', 'final_summary.csv'))
    rows = range(len(SHARPE_LABELS))[::-1]
    figure, ax = plt.subplots(figsize=(8, 4))
    ax.hlines(rows, valid, final, color=AXIS, lw=2, zorder=1)
    draw_points(ax, valid, BLUE, '검증', offset=-9, align='right')
    draw_points(ax, final, ORANGE, '최종', offset=9, align='left')
    ax.set_yticks(list(rows), SHARPE_LABELS.values())
    ax.axvline(0, color=ZERO_LINE, lw=1)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(-.6, 1.5)
    ax.set_xlabel('비용 차감 샤프비율')
    ax.legend(frameon=False, loc='lower right')
    figure.tight_layout()
    figure.savefig(RES / 'fig_sharpe.png', dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    nav_figure()
    sharpe_figure()
