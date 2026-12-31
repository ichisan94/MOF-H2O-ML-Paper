"""Conceptual MOF and water schematic with observed primary shortlist membership."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Polygon,FancyArrowPatch
import numpy as np
import pandas as pd

def draw_abstract():
    navy='#16354b'; teal='#007a75'; blue='#255e90'; rust='#b44824'; gray='#566b79'
    fig=plt.figure(figsize=(10,6),facecolor='white')
    a=fig.add_axes([0,0,1,1],xlim=(0,1000),ylim=(600,0));a.axis('off')
    def txt(x,y,s,size=14,c=navy,b=False,ha='left'):
        a.text(x,y,s,ha=ha,va='center',color=c,fontsize=size,weight='bold' if b else 'normal',family='DejaVu Sans',zorder=12)
    def line(p,q,c,w=1,z=1):
        a.plot(*zip(p,q),color=c,lw=w,solid_capstyle='round',zorder=z)
    def dot(p,r,c,edge='none',z=4):
        a.add_patch(Circle(p,r,facecolor=c,edgecolor=edge,lw=1.15,zorder=z))
    txt(12,33,'Finding the strongest water binders in porous frameworks',21,navy,True)
    txt(14,80,'2,142 metal–organic frameworks   ·   Simulated water affinity at 298 K',15,gray)
    line((14,110),(986,110),'#becdd4')
    # Stylized pore. Linkers are schematic, with no assignment to a specific MOF.
    pts=np.array([[41,241],[181,241],[181,393],[41,393]])
    back=pts+[83,-73]
    def link(p,q,c,z):
        v=q-p; u=v/np.linalg.norm(v); w=np.array([-u[1],u[0]])
        line(p,q,c,2.8,z)
        mid=(p+q)/2
        ring=[mid+19*(u*np.cos(t)+w*np.sin(t)) for t in np.arange(6)*np.pi/3]
        a.add_patch(Polygon(ring,fc='white',ec=c,lw=2,zorder=z+.1))
        dot(mid,9,'white',c,z+.2)
    for i in range(4):
        link(back[i],back[i-1],'#92b6c5',1)
        link(back[i],pts[i],'#608fa5',2)
    for p in back:dot(p,11,'#6497ab','white',3)
    for i in range(4):link(pts[i],pts[i-1],blue,4)
    for p in pts:dot(p,12,navy,'white',5)
    def water(x,y,t):
        for angle in (t-.912,t+.912):
            p=(x+25*np.cos(angle),y+25*np.sin(angle))
            line((x,y),p,gray,4,6);dot(p,9,'#f4f8fa',gray,8)
        dot((x,y),16,'#cf5439','white',9)
    water(120,306,1.8);water(252,359,-.65)
    a.add_patch(FancyArrowPatch((233,363),(154,316),connectionstyle='arc3,rad=-.22',arrowstyle='-|>',mutation_scale=15,color=teal,lw=1.7,linestyle='--',zorder=10))
    txt(153,453,'Water in a MOF pore',13,navy,True,'center')
    txt(327,150,'Training target',14,navy,True)
    txt(698,150,'21 candidates per shortlist',14,navy,True,'center')
    txt(971,150,'Hits',14,navy,True,'right')
    data=pd.read_csv('new/primary_ranks.csv')
    for i,(col,label,color) in enumerate([('cat9Rank','Hydrophilicity',rust),('tailRank','Strongest 5%',teal),('regRank','Log affinity',blue)]):
        y=216+86*i
        hit=data.sort_values(col).head(21).refRank.le(21).tolist()
        txt(326,y,label,14,color,True)
        for j,h in enumerate(hit):dot((506+19*j,y),7.1,color if h else 'white',color if h else '#92a3ae')
        txt(969,y,str(sum(hit)),18,color,True,'right')
    txt(326,424,'Predicted rank',12,gray)
    for rank in (1,5,10,15,21):
        x=506+19*(rank-1)
        line((x,402),(x,409),gray,1)
        txt(x,424,str(rank),12,navy,False,'center')
    txt(326,464,'Filled circles mark hits among the 21 strongest of 416 test MOFs.',11.5,gray)
    line((14,490),(986,490),'#becdd4')
    txt(14,526,'Training on the strongest 5% raised median recall from 22.7% to 59.5%',16,teal,True)
    txt(14,568,'Across 20 grouped partitions, regression reached 60.0%. Extreme values need verification.',12.5,gray)
    fig.savefig('figures/abstract.png',dpi=400,facecolor='white')
    fig.savefig('figures/abstract.pdf',facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    draw_abstract()
