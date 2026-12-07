"""СпецТАУ ЛР1. Квантование, вариант 2 = 11 mod 9

Запуск: python spectau_lab_01_quantization.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/spectau_lab_01_quantization/.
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

    # СпецТАУ ЛР1: непрерывная система, точный ZOH, квантователь в обратной связи.
    A=np.array([[0,1],[0,-5.]]) ; B=np.array([[0],[10.]]) ; C=np.array([[1.,0]])
    Ac=A-B@C; tlin=np.arange(0,30.0001,.001)
    cont=[]
    for ramp in [False,True]:
        inp=tlin if ramp else np.ones_like(tlin);_,out,_=signal.lsim((Ac,B,C,np.zeros((1,1))),U=inp,T=tlin);cont.append(out)
    def metrics(tt,yy,ramp=False):
        if ramp:
            er=tt-yy;tail=er[tt>=tt[-1]-5];return {'error_mean':np.mean(tail),'error_min':min(tail),'error_max':max(tail)}
        bad=np.flatnonzero(abs(yy-1)>.02);settle=(None if len(bad) and bad[-1]==len(yy)-1 else (float(tt[bad[-1]+1]) if len(bad) else 0))
        tail=yy[tt>=tt[-1]-5];return {'overshoot_percent':max(0,(max(yy)-1)*100),'settling_2pct':settle,'final':yy[-1],'tail_min':min(tail),'tail_max':max(tail)}
    def simulate(T,d,ramp):
        # dense intersample evolution, constant sampled controller output.
        steps=int(round(T/.001));dt=T/steps
        Ad,Bd,_,_,_=signal.cont2discrete((A,B,C,np.zeros((1,1))),dt)
        n=int(round(30/dt));tt=np.arange(n+1)*dt;xx=np.zeros(2);yy=np.empty(n+1);ctrl=0
        for k in range(n+1):
            yy[k]=xx[0]
            if k%steps==0:
                ref=tt[k] if ramp else 1.;feedback=xx[0] if d==0 else d*np.floor(xx[0]/d+.5);ctrl=ref-feedback
            xx=Ad@xx+Bd[:,0]*ctrl
        return tt,yy
    cases=[];traject={}
    for T,d in [(.01,0),(.1,0),(.5,0),(.01,.1),(.01,.25)]:
        Ad,Bd,_,_,_=signal.cont2discrete((A,B,C,np.zeros((1,1))),T);eig=np.linalg.eigvals(Ad-Bd@C)
        obj={'T':T,'d':d,'poles':eig,'Ad':Ad,'Bd':Bd[:,0]}
        for ramp in [False,True]:
            tt,yy=simulate(T,d,ramp);kind='ramp' if ramp else 'step';obj[kind]=metrics(tt,yy,ramp);traject[T,d,kind]=(tt,yy)
            csvsave(f't1_T{T}_d{d}_{kind}',['t','y','reference'],np.c_[tt[::10],yy[::10],tt[::10] if ramp else np.ones_like(tt[::10])])
        cases.append(obj)
    for kind in ['step','ramp']:
        plt.figure(figsize=(7,3.4));plt.plot(tlin,cont[1 if kind=='ramp' else 0],label='Непрерывная')
        for T,d in [(.01,0),(.1,0),(.5,0)]:
            tt,yy=traject[T,d,kind];plt.plot(tt,yy,label=f'T={T}',ls='--')
        plt.xlim(0,8)
        if kind=='ramp':plt.ylim(-.1,8)
        plt.xlabel('t, с');plt.ylabel('y');plt.legend();figsave('t1_'+kind)
    plt.figure(figsize=(7,3.4))
    for T,d in [(.01,0),(.01,.1),(.01,.25)]:
        tt,yy=traject[T,d,'step'];plt.plot(tt,yy,label=f'd={d}')
    plt.xlim(0,8);plt.xlabel('t, с');plt.ylabel('y');plt.legend();figsave('t1_quant')
    R['t1']={'continuous_step':metrics(tlin,cont[0]),'continuous_ramp':metrics(tlin,cont[1],True),'cases':cases}


    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
