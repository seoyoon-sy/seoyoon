"""논문 그림 공통 서식: 폭 190 mm(2단), 8 pt, 벡터 PDF + 600 dpi PNG."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from pathlib import Path
R = Path(__file__).resolve().parent.parent
OUT = R / '결과_논문그림'; DAT = OUT / '자료'
MM = 1 / 25.4
INK, MUTE, GRID = '#1a1a1a', '#6b6b6b', '#e6e6e6'
BLUE, ORANGE, AQUA, GRAY = '#257de0', '#f47230', '#00b894', '#8a8a8a'
def setup(lang):
    for f in fm.findSystemFonts():
        if f.endswith(('NanumGothic.ttf', 'NanumGothicBold.ttf')) or 'LiberationSans-' in f: fm.fontManager.addfont(f)
    plt.rcParams.update({
        'font.family': ['Liberation Sans', 'DejaVu Sans'] if lang == 'en' else ['NanumGothic', 'Liberation Sans', 'DejaVu Sans'],
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
        'axes.unicode_minus': lang == 'en', 'legend.frameon': False, 'legend.handlelength': 2.0, 'legend.borderaxespad': 0.3, 'legend.labelspacing': 0.35,
        'lines.linewidth': 1.2, 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
def tag(ax, s, title=None, dx=0.0):
    ax.set_title(f'({s})' + (f' {title}' if title else ''), loc='left', fontsize=8, pad=5, x=dx)
def grid(ax, axis='y'): ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True)
def save(fig, name, lang):
    for ext, kw in (('pdf', {}), ('png', dict(dpi=600))): fig.savefig(OUT / f'{name}_{lang}.{ext}', **kw)
    plt.close(fig); print(name, lang)
