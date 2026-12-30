"""Иллюстрации статьи, построенные по рядам расчёта движения."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import G, integrate, project

INK = '#122F46'
TEAL = '#00776F'
BLUE = '#214C78'
GREY = '#445F70'
RUST = '#BB4B24'
LINE = '#D2DEE1'
plt.rcParams.update({
    'font.family':'DejaVu Sans', 'font.size':8.9, 'text.color':INK,
    'axes.labelcolor':GREY, 'xtick.color':GREY, 'ytick.color':GREY,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.bottom':False,
    'axes.spines.left':False, 'pdf.fonttype':42, 'path.simplify':False,
})

def num(x,prec=2):
    return f'{x:.{prec}f}'.replace('.',',')

def save(fig,out,n):
    for fmt in ('png','pdf'):
        fig.savefig(out/f'fig{n}.{fmt}',dpi=360,facecolor='white')
    plt.close(fig)

def shapes(out,rows):
    state = integrate(np.loadtxt(out/'A630_states.csv',delimiter=',',skiprows=1),65.)
    bound = float(rows['A',630]['end_s'])
    fig,aa=plt.subplots(1,3,figsize=(6.76,2.38))
    fig.subplots_adjust(left=.01,right=.99,top=.855,bottom=.13,wspace=.065)
    for k,(ax,t) in enumerate(zip(aa,[0.,bound,60.])):
        metrics,z,err = project(t,state(t)[:,:3])
        bad = err>.1+1e-7
        ref=G.reshape(10,10)
        for g in (ref,ref.T):
            ax.plot(g.real,g.imag,lw=.5,c=LINE,zorder=1)
        ax.scatter(G.real,G.imag,marker='+',s=13,c='#849DA7',lw=.6,zorder=2)
        ax.scatter(z.real[~bad],z.imag[~bad],s=9,c=TEAL,ec='none',zorder=3)
        ax.scatter(z.real[bad],z.imag[bad],s=10,marker='D',c=RUST,ec='none',zorder=3)
        if k==1:
            j=err.argmax()
            ax.scatter(z.real[j],z.imag[j],s=48,ec=RUST,fc='none',lw=1,zorder=4)
        head=['а   Зенит','б   Через '+num(bound)+' с','в   Через 60 с'][k]
        ax.set_title(head,pad=5.5,fontsize=9.4,fontweight='bold',color=INK)
        ax.set(xlim=(-5.03,5.03),ylim=(-5.03,5.03),aspect='equal')
        ax.axis('off')
        ax.text(.5,-.106,'ε = '+num(metrics[0],3),ha='center',va='center',
                transform=ax.transAxes,color=RUST if k==2 else INK,fontsize=9.2)
    for x in [1/3,2/3]:
        fig.add_artist(plt.Line2D([x,x],[.065,.955],lw=.6,color=LINE,
                                  transform=fig.transFigure))
    save(fig,out,1)

def chart(height,unit,xlabel):
    fig,ax=plt.subplots(figsize=(6.76,height))
    fig.subplots_adjust(left=.057,right=.982,top=.78,bottom=.203)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=LINE,lw=.58)
    ax.tick_params(pad=4,length=0,labelsize=8.5)
    ax.set_xlabel(xlabel,labelpad=5,fontsize=8.7)
    ax.text(0,1.08,unit,fontsize=8.5,ha='left',transform=ax.transAxes,color=GREY)
    return fig,ax

def legend(ax):
    ax.legend(loc='lower center',bbox_to_anchor=(.48,1.175),frameon=False,
              borderaxespad=0,handlelength=2.75,handletextpad=.65,
              ncol=2,columnspacing=2,fontsize=8.8)

def call(ax,text,x,y,loc,color):
    ax.annotate(text,(x,y),xytext=loc,textcoords='offset points',ha='center',va='center',
                color=color,fontsize=8.8,weight='bold',zorder=6,
                bbox=dict(fc='white',ec='none',pad=.65),
                arrowprops=dict(arrowstyle='-',lw=.8,color=color,shrinkA=2,shrinkB=3))

def altitude(out,rows):
    fig,ax=chart(2.86,'Время наблюдения, с','Высота опорной орбиты, км')
    hs=sorted(h for code,h in rows if code=='A' and h<=700)
    for code,c,ln,m,lab in [
            ('A',BLUE,'-','o','А   Сторона 108 км'),
            ('B',TEAL,'--','s','Б   Угловой шаг 1,081° в зените')]:
        time=[float(rows[code,h]['T_main_s']) for h in hs]
        ax.plot(hs,time,color=c,lw=1.6,linestyle=ln,marker=m,ms=4.4,mew=.62,
                mec='white',label=lab,zorder=4 if code=='A' else 3)
    ax.set(xlim=(497,703),ylim=(-1.5,52),xticks=np.arange(500,701,20),
           yticks=np.arange(0,51,10))
    for k,h,c,loc in [('A',630,BLUE,(-18,-28)),('B',700,TEAL,(-24,-29))]:
        t=float(rows[k,h]['T_main_s'])
        call(ax,num(t)+' с',h,t,loc,c)
    legend(ax)
    save(fig,out,2)

def safety(out,rows):
    fig,ax=chart(2.85,'Минимальная дистанция, км','Время после прохождения зенита, мин')
    ax.axhspan(0,1,color='#FAEAE3',lw=0)
    ax.axhline(1,lw=.95,color=RUST,ls=':')
    ax.text(2.,1.68,'Порог 1 км',color=RUST,fontsize=8.3)
    for code,c,ls,name in [('A',TEAL,'-','Равные большие полуоси'),
                           ('flat',INK,'--','Исходные скорости по МНК')]:
        t,d=np.loadtxt(out/f'{code}_orbit.csv',delimiter=',',skiprows=1).T
        ax.plot(t/60,d,ls,lw=1.55,c=c,label=name,zorder=3)
        row=rows[code,630]
        x=float(row['closest_s'])/60
        y=float(row['d_orbit_km'])
        clr=TEAL if code=='A' else RUST
        ax.scatter(x,y,s=24,fc=clr,lw=.7,ec='white',zorder=5)
        call(ax,num(y,3)+' км',x,y,(51,-6) if code=='A' else (-49,14),clr)
    ax.set(xlim=(0,98),ylim=(-.5,16.3),xticks=[0,15,30,45,60,75,90],yticks=[0,4,8,12,16])
    legend(ax)
    save(fig,out,3)

def draw(out):
    with open(out/'summary.csv',encoding='utf-8-sig') as file:
        rows={(x['case'],int(x['h_km'])):x for x in csv.DictReader(file)}
    for fn in (shapes,altitude,safety):
        fn(out,rows)

if __name__=='__main__':
    draw(Path(__file__).resolve().parent/'results')
