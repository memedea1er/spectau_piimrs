"""ПИИМРС №2. Идентификация, вариант 11

Запуск: python piimrs_02_identification.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/piimrs_02_identification/.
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

    # ПИИМРС 2: идентификация из импульсной/переходной характеристики.
    num=[2.1,1.08,-.124];den=[1,1.95,2.4265,.9206]; t=np.linspace(0,30,1501)
    _,wi=signal.impulse((num,den),T=t);_,hs=signal.step((num,den),T=t)
    K=num[-1]/den[-1]; fits=[]
    def resp(par,order,kind):
        if order==1:
            k,T=par[0],np.exp(par[1]);return (k/T*np.exp(-t/T) if kind=='impulse' else k*(1-np.exp(-t/T)))
        c1,c0,d1,d0=par[0],par[1],np.exp(par[2]),np.exp(par[3])
        return (signal.impulse if kind=='impulse' else signal.step)(([c1,c0],[1,d1,d0]),T=t)[1]
    for kind,target in [('impulse',wi),('step',hs)]:
        for order in [1,2]:
            starts=([[1,np.log(.5)],[-.15,np.log(2)],[.5,np.log(2)]] if order==1 else [[2,-.12,np.log(1),np.log(1)],[1,-.1,np.log(2),np.log(.8)],[2,.1,np.log(2),np.log(2)]])
            bounds=([-20,-7],[20,12]) if order==1 else ([-30,-30,-7,-7],[30,30,7,7])
            best=None
            for start in starts:
                sol=optimize.least_squares(lambda p:resp(p,order,kind)-target,start,bounds=bounds,max_nfev=1000,ftol=1e-11,xtol=1e-11,gtol=1e-11)
                if best is None or sum(sol.fun**2)<sum(best.fun**2):best=sol
            pars=best.x; pred=resp(pars,order,kind)
            co=([pars[0]], [np.exp(pars[1]),1]) if order==1 else ([pars[0],pars[1]],[1,np.exp(pars[2]),np.exp(pars[3])])
            fits.append({'kind':kind,'order':order,'num':co[0],'den':co[1],'rmse':np.sqrt(np.mean((pred-target)**2)),'rel_l2':np.linalg.norm(pred-target)/np.linalg.norm(target),'dc':co[0][-1]/co[1][-1]})
        plt.figure(figsize=(7,3.2));plt.plot(t,target,label='Исходная система',lw=2)
        for fit in fits[-2:]:
            out=(signal.impulse if kind=='impulse' else signal.step)((fit['num'],fit['den']),T=t)[1]
            plt.plot(t,out,label=f"Модель {fit['order']}-го порядка",ls='--')
        plt.xlabel('t, с');plt.ylabel('w(t)' if kind=='impulse' else 'h(t)');plt.legend();figsave('p2_'+kind)
        csvsave('p2_'+kind,['t','original','order1','order2'],np.column_stack([t,target,*[(signal.impulse if kind=='impulse' else signal.step)((f['num'],f['den']),T=t)[1] for f in fits[-2:]]]))
    R['p2']={'poles':np.roots(den),'zeros':np.roots(num),'K':K,'fits':fits,'w0':wi[0],'hmax':max(hs),'t_hmax':t[np.argmax(hs)]}


    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
