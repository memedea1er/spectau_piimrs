"""ПИИМРС №3. Прямой поиск, вариант 11

Запуск: python piimrs_03_direct_search.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/piimrs_03_direct_search/.
"""
from pathlib import Path
import json, csv, itertools
import numpy as np
from scipy import signal, optimize, linalg, stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    BASE=Path(__file__).resolve().parent
    OUT=BASE/'results'/Path(__file__).stem; OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.grid':True,'figure.dpi':150})
    R={}
    def csvsave(name, headers, arr):
        with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(np.asarray(arr).tolist())
    def figsave(name):
        plt.tight_layout();plt.savefig(OUT/(name+'.png'));plt.close()
    def pack(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,(np.floating,np.integer)):return x.item()
        if isinstance(x,complex):return [x.real,x.imag]
        raise TypeError(type(x))

    # ПИИМРС 3: прямой сеточный поиск с последовательным уточнением.
    x=np.array([5.38,6.39,.81,4.17,2.32]);u=np.array([.42,.21,.74,.84,.93]);y=np.array([-12.19,-15.345,.195,-7.905,.195]);X=np.c_[x,u]
    center=np.array([-2.,5.]);lo=np.array([-4.,4.]);hi=np.array([0.,6.]);history=[]
    for h in [.1,.01,.001,.0001,.00001,.000001]:
        a=np.arange(lo[0],hi[0]+h*.2,h);b=np.arange(lo[1],hi[1]+h*.2,h)
        aa,bb=np.meshgrid(a,b,indexing='ij');err=np.sum((aa[...,None]*x+bb[...,None]*u-y)**2,axis=-1)
        idx=np.unravel_index(np.argmin(err),err.shape);center=np.array([a[idx[0]],b[idx[1]]]);history.append([h,*center,err[idx]])
        lo=np.maximum([-4,4],center-10*h);hi=np.minimum([0,6],center+10*h)
    ls=np.linalg.lstsq(X,y,rcond=None)[0];pred=X@center
    R['p3']={'history':history,'a':center[0],'b':center[1],'ls':ls,'sse':sum((pred-y)**2),'data':np.c_[np.arange(1,6),x,u,y,pred,y-pred],'normal_A':X.T@X,'normal_b':X.T@y}
    csvsave('p3_results',['k','x','u','y','prediction','residual'],R['p3']['data'])
    a=np.linspace(-4,0,180);b=np.linspace(4,6,180);aa,bb=np.meshgrid(a,b);err=np.sum((aa[...,None]*x+bb[...,None]*u-y)**2,axis=-1)
    plt.figure(figsize=(6,3.5));plt.contour(aa,bb,err,levels=[1,5,20,50,100,200,400]);plt.plot(*center,'ro',label='Минимум');plt.xlabel('a');plt.ylabel('b');plt.legend();figsave('p3')


    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
