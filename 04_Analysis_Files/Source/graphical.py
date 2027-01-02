"""Render the checked shortlist allocation SVG with Inkscape."""
from pathlib import Path
import shutil,subprocess

def draw_abstract():
    svg=Path(__file__).resolve().parent/'figures'/'abstract.svg'
    if not shutil.which('inkscape'):
        print('Inkscape unavailable. Retaining the supplied graphical abstract.')
        return
    for ext,options in [('png',['-w','3600']),('pdf',['--export-text-to-path'])]:
        subprocess.run(['inkscape',str(svg),*options,'-o',str(svg.with_suffix('.'+ext))],check=True)
if __name__=='__main__':draw_abstract()
