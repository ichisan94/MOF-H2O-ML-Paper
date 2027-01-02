"""Rebuild the combined parity atlas. Requires reportlab and Pillow."""
import csv
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
here=Path(__file__).resolve().parents[1]/"02_Figures/SI"
out=Canvas(str(Path.cwd()/'Rebuilt_Parity_Atlas.pdf'),pagesize=(842,595))
out.setTitle('Water affinity at 298 K | Benchmark and development parity')
with (here/'Index.csv').open(encoding="utf8") as f:
 for r in csv.DictReader(f):
    if not r['Caption'].split('.')[0].startswith('Figure S'):continue
    n=int(r['Caption'].split('.')[0][8:])
    if not 16<=n<=42:continue
    x=ImageReader(str(here/r['File']))
    w,h=x.getSize();scale=min(782/w,472/h)
    out.setFillColorRGB(.08,.22,.31);out.setFont('Helvetica-Bold',16)
    out.drawString(28,555,r['Caption'].split('.')[0]+'    '+('Original regression benchmark' if n<39 else 'Regression refinement on source folds'))
    out.setFont('Helvetica',11);out.drawRightString(810,555,f'{n-15} / 27')
    out.drawImage(x,(842-w*scale)/2,55+(472-h*scale)/2,w*scale,h*scale,mask='auto')
    out.drawString(28,26,'Pooled validation (1,726) and original test (416). Dashed lines indicate equality.' if n<39 else 'Development records only (1,726). Orange marks reported log affinity at or above zero. Dashed lines indicate equality.')
    out.showPage()
out.save()
