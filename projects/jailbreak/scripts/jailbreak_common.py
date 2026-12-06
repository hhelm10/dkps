"""Shared paths + artifact-saving for the jailbreak project scripts.

Every jailbreak_*.py artifact script imports this first. Unlike trubric, it pins the
working directory to the PROJECT root (projects/jailbreak/), because the project's
step scripts (pipeline, rebuttal experiments, compute stages) all use project-relative
paths such as data/responses/ and data/dkps/. Run step scripts from projects/jailbreak/
as well: `python scripts/<step>.py`.

save_artifact / save_text_artifact write the canonical artifact files into
projects/jailbreak/artifacts/ (git history is the version control).
"""
import os
import sys

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO = os.path.abspath(os.path.join(PROJECT, '..', '..'))
os.chdir(PROJECT)
sys.path.insert(0, os.path.join(PROJECT, 'scripts'))   # step modules + jailbreak_dkps package
sys.path.insert(0, os.path.join(REPO, 'scripts'))      # hv_style (house style canon)

DATA = 'data'
ART = 'artifacts'


def save_artifact(fig, name, dpi=200, pad=0.03, facecolor=None):
    """PNG (raster preview) + vector PDF (for the paper / poster)."""
    import matplotlib.pyplot as plt
    kw = dict(dpi=dpi, bbox_inches='tight', pad_inches=pad)
    if facecolor is not None:
        kw['facecolor'] = facecolor
    for ext in ('png', 'pdf'):
        fig.savefig(f'{ART}/{name}.{ext}', **kw)
    plt.close(fig)
    print(f'wrote {ART}/{name}.png/.pdf')


def save_text_artifact(name, ext, text):
    open(f'{ART}/{name}.{ext}', 'w').write(text)
    print(f'wrote {ART}/{name}.{ext}')


def run_step(script, *args):
    """Run a project step script (compute stage) in-process with the given argv."""
    import runpy
    old = sys.argv
    sys.argv = [script, *args]
    try:
        runpy.run_path(os.path.join(PROJECT, 'scripts', script), run_name='__main__')
    finally:
        sys.argv = old


# ── poster (Helivan Blues) conventions shared by jailbreak_poster*.py ──
POSTER_WIDTH = 7.0          # inches; scaled up to the ~12 in poster column
GOLD = '#fca72a'            # helivan gold (hv_style.CMAP_DIV)
# method -> (display label, hv_style role); colours/linestyles fixed across all figures
METHODS = [
    ('sample', 'Sample score', 'baseline_gray'),
    ('rasch', 'Rasch IRT', 'baseline_pale'),
    ('dkps', 'DKPS', 'focus'),
    ('dkps_rasch_sample', 'DKPS + Rasch + sample', 'comparator'),
    ('ensemble', 'Ensemble', 'anchor'),
]
POSTER_SHOW = {'sample', 'dkps', 'ensemble'}   # methods drawn on the poster
TRANSFER_RULE_ROLE = {'near': 'focus', 'family': 'baseline_gray', 'random': 'baseline_pale'}
