from analysis import *
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
navy='#143751';green='#00766e';rust='#b94b20';gray='#647889'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':gray,'text.color':navy,'axes.labelcolor':navy,'axes.titlecolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.titleweight':'bold'})
fig,ax=plt.subplots(2,2,figsize=(9,6.7))
fig.subplots_adjust(left=.105,right=.978,bottom=.09,top=.93,wspace=.37,hspace=.56)
u,v,w,h=ax.flat
u.scatter(r.R2,r.recall*100,color=gray,s=32,alpha=.67)
for k,label,offset,color in [('Original_CatBoost','CatBoost',(4,9),navy),('Expanded_stack','Expanded',(-48,-28),green),('KRR','Kernel ridge',(-69,7),rust)]:
 p=r.set_index('model').loc[k];u.scatter(p.R2,100*p.recall,s=45,c=color);u.annotate(label,(p.R2,100*p.recall),xytext=offset,textcoords='offset points',color=color,fontsize=9,bbox=dict(facecolor='white',edgecolor='none',pad=.4))
u.set(xlabel='Pooled R²',ylabel='Recall (%)',ylim=(r.recall.min()*100-1,75))
u.set_title('a   All 24 procedures',loc='left')
keys=['Original_CatBoost','Nested_stack','Expanded_stack','KRR','CatBoost','LGBM']
labels=['Original CB','First stack','Expanded','Kernel ridge','Tuned CB','LightGBM']
j=np.arange(len(keys))[::-1];D=b.loc[keys]
v.barh(j+.17,D.LnHits/68*100,.32,color=green,label='Ln');v.barh(j-.17,D.otherHits/19*100,.32,color=rust,label='Other')
v.set(yticks=j,yticklabels=labels,xlim=(0,100),xlabel='Recall within family (%)');v.set_title('b   Family recovery',loc='left')
w.barh(j,D.Ln,.62,color=green);w.barh(j,87-D.Ln,.62,left=D.Ln,color=rust)
for yy,ll in zip(j,D.Ln):w.text(ll-2,yy,str(int(ll)),va='center',ha='right',color='white',weight='bold')
w.set(yticks=j,yticklabels=labels,xlim=(0,87),xticks=[0,20,40,60,87],xlabel='Nominations out of 87');w.set_title('c   Shortlist composition',loc='left')
v.legend(ncol=2,loc='lower right',bbox_to_anchor=(1,.01),fontsize=8,framealpha=1,borderpad=.2,handlelength=1)
v.set_ylim(-1.5,5.6)
for k,c,marker,lab in zip(keys[:3],[gray,navy,green],['s','o','x'],labels[:3]):
 vals=[100*len(set(top(y,n))&set(top(q[k],n)))/n for n in [18,35,87,173]]
 h.plot(range(4),vals,color=c,label=lab,marker=marker,ms=7,lw=1.5,linestyle='--' if k=='Expanded_stack' else '-')
h.set(xticks=range(4),xticklabels=['1%','2%','5%','10%'],xlabel='Screening fraction',ylabel='Recall (%)',ylim=(15,80));h.legend(frameon=False,fontsize=8,ncol=2,loc='lower right');h.set_title('d   Recovery by budget',loc='left')
fig.savefig('trade.png',dpi=255)
fig=plt.figure(figsize=(9,4.5))
def box(x,y,w,h,t,s,c):
 fig.add_artist(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',edgecolor=c,facecolor=c+'0B',lw=1.3,transform=fig.transFigure))
 fig.text(x+.015,y+h-.065,t,color=c,weight='bold',fontsize=12)
 fig.text(x+.015,y+h-.095,s,va='top',fontsize=10.8,linespacing=1.35)
box(.02,.765,.96,.21,'2,142 matched frameworks at 298 K','2,145 identifier matches  •  3 missing responses excluded  •  1,455 source groups',navy)
box(.02,.405,.46,.29,'1   Original benchmark','1,726 development records  |  416 test records\nRegression and binary classification\n20 further partitions for target comparisons',navy)
box(.52,.405,.46,.29,'2   Regression refinement','1,726 development records only\n5 outer folds  |  4 inner folds  |  58 candidates\nTuning and weights fitted inside training folds',green)
box(.02,.025,.46,.31,'Test errors informed the redesign','Original test predictions remain historical.\nTransfer, calibration and loading filters\ncharacterize the original procedures.',rust)
box(.52,.025,.46,.31,'Retrospective comparison','24 procedures compared by pooled RMSE\n87 nominations evaluated by family\nSeparate refit with 1,129 connected components',green)
fig.savefig('flow.png',dpi=245)
