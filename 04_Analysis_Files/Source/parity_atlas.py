'''Regenerate Figures S16 through S38 from saved water-affinity predictions.'''
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.backends.backend_pdf import PdfPages

out = Path('figures')
out.mkdir(exist_ok=True)
a = pd.read_csv('predictions.csv')
ref = pd.read_csv('parity_reference.csv', dtype=str)
models = ref.model.unique()
assert len(models) == 23 and len(a) == 2142 and (a.split == 'test').sum() == 416
tabs = [ref[ref.table == name].set_index('model')[['R2','RMSE','MAE']].T.to_dict('list') for name in ('S14','S15')]
blue = '#204d69'
metrics = []
pdf = PdfPages(out / 'H2O_Parity_Atlas.pdf')
for k,m in enumerate(models):
 fig=plt.figure(figsize=(11,7))
 fig.text(.5,.943,f'{k+1:02d}    {m}    |    H₂O Henry coefficient at 298 K',ha='center',color=blue,fontsize=18)
 for j,label in enumerate(['a   Pooled validation','b   Held-out test']):
  b=a[(a.split=='test')==bool(j)];x=b.H2O_log10_KH.values;y=b[m].values;e=y-x
  v=[1-e@e/np.sum((x-x.mean())**2),np.sqrt(np.mean(e**2)),np.mean(abs(e))]
  assert [f'{u:.3f}' for u in v]==tabs[j][m]
  metrics.append([f"S{k+16}",m,label[4:],len(x),*v])
  ax=fig.add_axes([.081+.45*j,.172,.381,.381*11/7])
  h=ax.hexbin(x,y,gridsize=43,extent=(-12.5,8.5,-12.5,8.5),mincnt=1,cmap='viridis',norm=LogNorm(1,300),linewidths=.18)
  assert h.get_array().sum()==len(x) and h.get_array().max()<=300
  ax.plot([-12.5,8.5],[-12.5,8.5],'--',lw=1.3,color='#ee7744')
  ax.set(xlim=(-12.5,8.5),ylim=(-12.5,8.5),xticks=range(-12,9,4),yticks=range(-12,9,4))
  ax.set_title(f'{label}  (n = {len(x):,})',loc='left',color=blue,weight='bold',fontsize=13,pad=31)
  ax.text(0,1.025,'R² = %.3f     RMSE = %.3f     MAE = %.3f'%tuple(v),transform=ax.transAxes,fontsize=11.5)
  ax.spines[['right','top']].set_visible(False);ax.spines[['left','bottom']].set_color(blue);ax.tick_params(labelsize=11)
 fig.text(.019,.475,r'Predicted log₁₀ $K_{\mathrm{H}}$',rotation=90,ha='center',va='center',fontsize=15)
 fig.text(.5,.047,r'Reference log₁₀ $K_{\mathrm{H}}$',ha='center',fontsize=15)
 cb=fig.colorbar(h,cax=fig.add_axes([.935,.172,.013,.599]),ticks=[1,10,100,300],format='%d');cb.ax.set_title('Count',fontsize=10,pad=9)

 fig.savefig(out / f'Figure_S{k+16}_{m}.png',dpi=190)
 fig.text(.015,.006,f'Figure S{k+16}. {m} predictions for water affinity. Dashed lines indicate equality. Color shows counts per hexagon on a logarithmic scale.',fontsize=9)
 pdf.savefig(fig)
 plt.close(fig)
pdf.close()
pd.DataFrame(metrics,columns=['figure','model','split','n','R2','RMSE','MAE']).to_csv('parity_metrics.csv',index=False)
print('Verified all 46 panels against Tables S14 and S15.')
