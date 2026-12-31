import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import roc_curve,precision_recall_curve
from pathlib import Path
Path('figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#1b3445','axes.titleweight':'bold','axes.titlesize':11,'figure.dpi':120,'legend.frameon':False,'legend.fontsize':8.5,'axes.axisbelow':True})
blue,red,green,gray='#255278','#C04F24','#008176','#697983'
def read(k):return pd.read_csv('stats/'+k+'.csv')
def sub(n=2,h=3.4):
 global fig,axs
 fig,axs=plt.subplots(1,n,figsize=(8,h),layout='constrained',squeeze=False);return axs[0] if n>1 else axs[0][0]
def save(k):
 for ax in axs[0]:
  if ax.axison:ax.grid(axis='y',color='#dce2e5',lw=.5)
 fig.savefig('figures/'+k+'.png',dpi=280,facecolor='white');plt.close(fig)
def axes(ax,title,x,y):ax.set(title=title,xlabel=x,ylabel=y)
def bar(ax,n,v,title,x,c=blue):
 ax.barh(n,v,color=c,height=.68,hatch='//' if c==green else None,edgecolor='white',lw=.2);ax.invert_yaxis();axes(ax,title,x,'')
def line(ax,x,y,l,c=blue):ax.plot(x,y,{'#255278':'o-','#008176':'s--','#C04F24':'^-.','black':'x:'}[c],ms=4,lw=1.7,color=c,label=l)
D=pd.read_csv('data.csv').dropna(subset='H2O_log10_KH').reset_index(drop=True);X=pd.read_csv('features.csv')
C=read('cases');T=C.query("split=='test'");E=read('experiments').set_index('key');R=E.filter(regex='^repeat',axis=0).sort_index(key=lambda x:x.str[6:].astype(int));B=read('budgets');M=pd.read_csv('benchmark.csv');S=read('shapmean')
def short(v):return v.replace('CoRE2019_','').replace('fragment_','Frag. ').replace('metal_','').replace('AV_VF','Void fraction').replace('AV_cm3_g','AV / mass').replace('cm3_g','Density').replace('ASA_m2_cm3','ASA / vol.').replace('ASA_m2_g','ASA / mass')
a,b=sub()
for val,col in [(0,blue),(1,red)]:
 t=C[C.OMS==val];a.hist(t.actual,bins=np.arange(-8.5,5,.35),alpha=.65,color=col,label=['No OMS','OMS'][val])
a.axvline(-3,c='k',ls='--');a.legend();axes(a,'a   Water affinity','log₁₀ K$_H$','Frameworks')
w=read('groups');b.hist(w[w.n>1].span,bins=np.arange(0,10,.4),color=green);axes(b,'b   Within-group spread','Maximum minus minimum (log units)','Multirow groups');save('population')
a,b=sub()
for x in [a,b]:
 x.scatter(T.actual,T.pred if x==a else T.error,s=12,color=np.where(T.actual>=0,red,blue),alpha=.65,edgecolors='none')
a.plot([-9,5],[-9,5],'k--',lw=1);axes(a,'a   CatBoost parity','Reference log₁₀ K$_H$','Prediction')
b.axhline(0,c='k',ls='--');axes(b,'b   Signed errors','Reference log₁₀ K$_H$','Prediction minus reference');save('parity')
a,b=sub()
for name,p,c in [('Extra Trees',T.prob,green),('CatBoost',T.pred,blue)]:
 x,y,_=roc_curve(T.positive,p);a.plot(x,y,label=name,color=c,ls='--' if c==green else '-')
 y,x,_=precision_recall_curve(T.positive,p);b.plot(x,y,label=name,color=c,ls='--' if c==green else '-')
a.plot([0,1],[0,1],'k:',lw=1);b.axhline(T.positive.mean(),c='k',ls=':');a.legend();b.legend();axes(a,'a   ROC curves','False-positive rate','True-positive rate');axes(b,'b   Precision and recall','Recall','Precision');save('roc')
a,b=sub(h=4.3);w=E.filter(regex='block',axis=0).sort_values('R2',ascending=False);bar(a,w.index.str[5:],w.R2,'a   CatBoost','Test R²');bar(b,w.index.str[5:],w.AUC,'b   Extra Trees','Test ROC AUC',green);b.set_xlim(.5,.91);save('blocks')
a,b=sub(h=3.8);u=S.head(10);bar(a,u.feature.map(short),u.average,'a   Local contributions','Mean absolute SHAP value')
u=pd.read_csv('CatBoost_importance.csv');u=u[~u.feature.str.startswith('ALL')].head(10);bar(b,u.feature.map(short),u['mean'],'b   Permutation losses','Increase in RMSE',green);save('shap')
fig=plt.figure(figsize=(8.2,5.95),layout='constrained')
grid=fig.add_gridspec(2,2,height_ratios=[1,1])
a,b,c=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
axs=np.array([[a,b,c]])
for ax,side in [(a,'high'),(b,'low')]:
 w=B.query('pct==5 and side==@side')
 for rule,col,l in [('standard',blue,'Affinity'),('diverse',green,'One per group'),('probability',red,'Class score')]:
  u=w[w.rule==rule];line(ax,u.budget,u.hits,l,col)
 ax.plot([0,208],[0,10.5],':',c='k',label='Random mean');ax.legend(loc='lower right');ax.set_ylim(-.6,22);axes(ax,'a   Strongest 21' if ax==a else 'b   Weakest 21','Candidates checked','Hits')
r=pd.read_csv('new/repeats.csv').query('s<20').groupby('f').median()
for j,(nm,lab,col,hatch) in enumerate([('Reg','Regression',blue,''),('Hyd','Hydrophilicity',red,'//'),('Upper','Upper 5%',green,'..'),('OM','Metal and OMS','#725592','xx')]):
 c.bar(np.arange(4)+(j-1.5)*.205,100*r[nm],width=.2,label=lab,color=col,hatch=hatch,edgecolor='white')
c.set_xticks(range(4),['1%','2%','5%','10%']);c.set_ylim(0,82)
axes(c,'c   Median recall across 20 partitions','Fraction screened and reference fraction','Strong-binder recall (%)')
c.legend(ncol=4,loc='upper center',fontsize=9)
save('budget')
a,b=sub()
line(a,range(1,21),R.R2,'R²');line(a,range(1,21),R.AUC,'AUC',green);a.legend();axes(a,'a   Prediction','Partition','Score')
line(b,range(1,21),R.high/R.k,'CatBoost');line(b,range(1,21),R.highq/R.k,'Extra Trees',red);b.legend();axes(b,'b   Strongest 5%','Partition','Recall')
for x in [a,b]:x.set_xticks([1,5,10,15,20]);x.set_ylim(0,1)
save('repeat')
for k in ['top','metal']:
 a,b=sub(h=4);w=E.filter(regex='^'+k,axis=0).sort_values('R2',ascending=False);names=w.index.str[len(k):]
 bar(a,names,w.R2,'a   Affinity','R²',[blue if t>=0 else red for t in w.R2]);a.axvline(0,c='k',lw=.7)
 if k=='top':a.set_xscale('symlog',linthresh=.5);a.set_xticks([-6,-1,0,.5],['−6','−1','0','0.5'])
 if k=='top':
  for tx in [-.5,.5]:a.axvline(tx,color='gray',ls=':',lw=.9)
 bar(b,names,w.AUC,'b   Hydrophilicity','ROC AUC',green);b.axvline(.5,c='k',ls='--');save(k)
a,b=sub()
for k,c in [('raw',blue),('Platt',green),('iso','black'),('CatLogit',red)]:
 w=read('bins').query('model==@k');line(a,w['mean'],w.rate,k,c)
a.plot([0,1],[0,1],'k:');a.legend();axes(a,'a   Reliability','Mean probability','Positive fraction')
w=read('thresholds').query("method=='ET'");b.plot(w.threshold,w.trainMCC,label='Training folds',c=blue);b.plot(w.threshold,w.MCC,label='Test',c=red);b.legend();axes(b,'b   Decision threshold','Extra Trees probability','MCC');save('cal')
a,b=sub()
w=read('bands');a.plot([.8,.95],[.8,.95],'k:')
for k,c in [('rows',blue),('groups',green)]:
 u=w[w.method==k];line(a,u.level,u.coverage,k,c);line(b,u.level,u['tail'],k,c)
for x in [a,b]:x.legend();x.set_xticks([.8,.9,.95])
axes(a,'a   All records','Nominal coverage','Coverage');axes(b,'b   Reference log₁₀ K$_H$ ≥ 0','Nominal coverage','Coverage');save('bands')
a,b=sub()
w=read('cutoff');line(a,w.cutoff,w.positive,'Reference');line(a,w.cutoff,w.called,'Predicted',red);a.legend();axes(a,'a   Counts above specification','Cutoff (log units)','Frameworks')
line(b,w.cutoff,w.AUC,'ROC AUC');line(b,w.cutoff,w.MCC,'MCC',red);b.legend();axes(b,'b   Score and decision','Cutoff (log units)','Score');save('cutoff')
a,b=sub()
for ax,ycol,title in [(a,'R2','a   Regression'),(b,'AUC','b   Classification')]:
 for seed in range(5):
  u=E.loc[[f'learn{f}_{seed}' for f in [10,25,50,75]]+['blockGOMF']];ax.plot([10,25,50,75,100],u[ycol],color=blue if ax==a else green,lw=1.2,alpha=.68,marker='o',ms=3)
 axes(ax,title,'Training groups retained (%)','Test R²' if ax==a else 'Test ROC AUC')
save('learn')
a,b=sub()
for ax,metric,title in [(a,'RMSE','a   Prediction error'),(b,'hits5','b   Strongest 5%')]:
 u=M.query("part=='eval' and split=='OOF'").dropna(subset='R2').set_index('model');v=M.query("part=='eval' and split=='test'").set_index('model').loc[u.index]
 ax.scatter(u.RMSE,v[metric],s=30,color=blue);axes(ax,title,'Cross-validation RMSE','Test '+metric if ax==a else 'Hits among 21')
 for nm in ['CatBoost','GP','Tree']:
  if nm=='CatBoost' and ax==a:
   ax.annotate(nm,(u.loc[nm].RMSE,v.loc[nm,metric]),fontsize=8,xytext=(1,19),textcoords='offset points',arrowprops=dict(arrowstyle='-',color=blue,lw=.8,shrinkB=4))
   continue
  ax.annotate(nm,(u.loc[nm].RMSE,v.loc[nm,metric]),fontsize=8,xytext=(3,4) if nm=='CatBoost' else ((-27,6) if nm=='Tree' else (-24,-11)),textcoords='offset points')
save('ranking')
a,b=sub()
w=read('perturb')
for ax,m,title in [(a,'flips','a   Class changes'),(b,'retained','b   Strongest 21 retained')]:
 ax.boxplot([v[m] for _,v in w.groupby('sd')],tick_labels=['0.05','0.1','0.25','0.5','1'],showfliers=False);axes(ax,title,'Noise SD (log units)','Frameworks')
save('noise')
a,b=sub()
for ax,c,title in [(a,'CoRE2019_PLD','a   Pore limiting diameter (Å)'),(b,'fragment_O','b   Oxygen token fraction')]:
 for om,col in [(0,blue),(1,red)]:
  j=X.OMS==om
  if ax==b:j&=X.fragment_missing==0
  ax.scatter(X.loc[j,c],D.loc[j,'H2O_log10_KH'],s=6,alpha=.4,edgecolors='none',c=col,label=['No OMS','OMS'][om])
 ax.axhline(-3,c='k',ls=':');ax.legend();axes(ax,title,'','Reference log₁₀ K$_H$')
save('chem')
a,b=sub()
for k,c in [('ET',green),('Cat',blue)]:
 w=read('costs').query('model==@k');line(a,w.ratio,w.selected,k,c);line(b,w.ratio,w.FN,k,c)
for ax in [a,b]:ax.set_xscale('log');ax.legend()
axes(a,'a   Follow-up demand','Relative cost of a miss','Selected');axes(b,'b   Missed positives','Relative cost of a miss','False negatives');save('cost')
a,b=sub()
for ax,x in [(a,1),(b,-1)]:
 for name,col,color in [('Affinity','pred',blue),('Class score','prob',green)]:
  j=(x*T[col]).rank(ascending=False,method='first');u=(x*T.actual).rank(ascending=False,method='first');ax.scatter(u[u<=21],j[u<=21],s=22,label=name,c=color,marker='x' if color==green else 'o')
 ax.axhline(21,ls=':',c='black');ax.legend();axes(ax,'a   Strongest' if x==1 else 'b   Weakest','Reference rank from selected end','Rank to inspect')
save('miss')
a,b=sub()
w=read('loss').query("set=='Test'").sort_values('high',ascending=False);l=w.model.str.replace('Quantile:alpha=','Q ',regex=False).str.replace('Huber:delta=1','Huber',regex=False)
l=l.replace({'rank':'Rank','weighted':'Weighted','trim':'Trim','hydro':'Hydro','compact':'Compact','tailhigh':'High class','taillow':'Low class','balanced':'Balanced','nonredundant':'Reduced','baseline':'Reference'})
bar(a,l,w.high,'a   Strongest 21','Hits');bar(b,l,w.low,'b   Weakest 21','Hits',green);save('loss')
a,b=sub(h=3.8)
for ax,df,key,label in [(a,E.filter(regex='^null',axis=0),'R2','a   Regression'),(b,E.filter(regex='^null',axis=0),'AUC','b   Classification')]:
 ax.scatter(range(1,11),df[key],c=gray);ax.axhline(E.loc['blockGOMF',key],c=green,label='Observed training labels');ax.legend(loc='center');axes(ax,label,'Label permutation',key if key=='AUC' else 'R²')
save('null')
from matplotlib.patches import FancyBboxPatch
a=sub(1,4);a.axis('off');a.set(xlim=(0,1),ylim=(0,1))
for i,(left,right) in enumerate([('Reference records','2,145 matched refcodes   •   3 missing coefficients'),('Paired endpoints','2,142 log coefficients   •   836 hydrophilic records'),('Group partition','1,726 training records   •   416 held out'),('Five training folds','23 regressors ranked by RMSE   •   6 classifiers by MCC'),('Test decisions','Magnitude   •   class calls   •   two ranked tails'),('Transfer checks','20 partitions   •   12 nets   •   metal holdouts')]):
 yy=.91-i*.163
 a.add_patch(FancyBboxPatch((.01,yy-.059),.98,.118,boxstyle='round,pad=.005',fc='#edf4f7' if i%2==0 else '#e4f3ee',ec='none'))
 a.text(.026,yy,left,va='center',color=blue,weight='bold',fontsize=10.5);a.text(.32,yy,right,va='center',fontsize=10)
 if i<5:a.annotate('',xy=(.17,yy-.112),xytext=(.17,yy-.046),arrowprops=dict(arrowstyle='->',color=green))
save('flow')
from graphical import draw_abstract
draw_abstract()
