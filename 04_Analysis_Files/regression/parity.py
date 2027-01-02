import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib.ticker import MaxNLocator
q=pd.read_csv('tune/predictions_tuned.csv');y=q.H2O_log10_KH.to_numpy()
r=pd.read_csv('tune/H2O_Tuning_Comparison.csv')
labels=['Expanded stack','Four-model mean','CatBoost residuals','Specialist stack','Initial stack','Tuned stack','Ridge residuals','Kernel ridge','Support vector regression','Inner RMSE selection','Extra Trees','Deep neural network','Multitask network','Tuned CatBoost','Chemistry CatBoost','Composite kernel','XGBoost','Quantile mean','Tail-weighted CatBoost','LightGBM','Soft mixture of experts','Random forest','Ordinal mean','Original CatBoost']
names=dict(zip(r.model,labels))
navy='#163a54';teal='#00786e';orange='#be4e25';gray='#627589'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':gray,'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'xtick.color':navy,'ytick.color':navy})
def finish(fig,n):
 fig.savefig(n+'.png',dpi=240,facecolor='white');plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(8.6,4.65));fig.subplots_adjust(left=.088,right=.985,bottom=.17,top=.83,wspace=.22)
v=q.Expanded_stack.to_numpy()
for j,z in enumerate([v,v-y]):
 a=ax[j];a.scatter(y,z,s=9,c=np.where(y>=0,orange,teal),alpha=.48,linewidths=0)
 a.set_xlim(-9,5);a.set_xticks([-8,-6,-4,-2,0,2,4]);a.set_xlabel('Reference log₁₀ K$_{\u200b\\mathrm{H}}$'.replace('\u200b',''),fontsize=12)
 a.set_title(['a   Expanded stack','b   Signed prediction error'][j],loc='left',weight='bold',fontsize=12)
 a.set_ylabel(['Predicted log₁₀ K$_{\\mathrm{H}}$','Prediction − reference'][j],fontsize=11)
 if not j:a.plot([-9,5],[-9,5],'--',lw=1.2,color=navy);a.set_ylim(-9,5)
 else:a.axhline(0,ls='--',color=navy,lw=1)
fig.text(.09,.938,'1,726 outer predictions     |     R² = 0.6246     |     RMSE = 1.3485     |     MAE = 0.9886',fontsize=12)
finish(fig,'finalmodel')
for k in range(4):
 fig,axes=plt.subplots(2,3,figsize=(12,7.16));fig.subplots_adjust(left=.076,right=.98,bottom=.105,top=.90,wspace=.16,hspace=.40)
 for j,a in enumerate(axes.flat):
  n=6*k+j;t=r.iloc[n];z=q[t.model]
  a.scatter(y,z,s=5,c=np.where(y>=0,orange,teal),alpha=.46,linewidths=0)
  a.plot([-9,6],[-9,6],ls='--',lw=1,color=navy)
  a.set(xlim=(-9,6),ylim=(-9,6),aspect='equal',xticks=[-8,-4,0,4],yticks=[-8,-4,0,4])
  a.set_title(chr(97+j)+'   '+labels[n],fontsize=12,weight='bold',pad=21)
  a.text(.5,1.02,f'R² {t.R2:.4f}    RMSE {t.RMSE:.3f}',ha='center',transform=a.transAxes,fontsize=11)
  assert z.min()>=-9 and z.max()<=6
 fig.text(.52,.025,'Reference log₁₀ K$_{\\mathrm{H}}$',ha='center',fontsize=14)
 fig.text(.035,.5,'Predicted log₁₀ K$_{\\mathrm{H}}$',rotation=90,va='center',fontsize=14)
 finish(fig,'supp'+str(k))
