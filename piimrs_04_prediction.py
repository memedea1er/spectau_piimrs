"""ПИИМРС №4. Прогноз, вариант 11; управление условно при Δa = Δu

Запуск: python piimrs_04_prediction.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/piimrs_04_prediction/.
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

    # ПИИМРС 4: точный прогноз свободного движения; управление условно аддитивно по a.
    yd=lambda t:1.5+.5*np.exp(t*t)
    f=lambda t:4*np.exp(.5-t)
    times=np.array([.7,.78,.86,.87]);a0=-.9;initial=a0+f(.7)
    table=[];a=a0
    for i in range(3):
        now,nxt=times[i:i+2];free=a+f(nxt);desired=yd(nxt);delta=(.1 if i==0 else desired-free)
        a+=delta;out=a+f(nxt);table.append([now,nxt,nxt-now,free,desired,delta,a,out,desired-out])
    R['p4']={'Y0':initial,'yd0':yd(.7),'initial_error':yd(.7)-initial,'table':table,'a_required':yd(times)-f(times),'times':times}
    csvsave('p4_conditional',['t_start','t_end','dt','free_forecast','target','delta_a','new_a','output_end','error_end'],table)
    tt=np.linspace(.7,.87,501);yy=np.empty_like(tt)
    for i,z in enumerate(tt):
        j=min(np.searchsorted(times[1:],z,side='right'),2);yy[i]=table[j][6]+f(z)
    plt.figure(figsize=(7,3));plt.plot(tt,yd(tt),label='Цель');plt.plot(tt,a0+f(tt),label='Без управления');plt.plot(tt,yy,label='Условный аддитивный регулятор');plt.xlabel('t, с');plt.ylabel('y');plt.legend();figsave('p4')


    R['p4']['assumption']='Закон a(u) не задан; числовое управление рассчитано при Δa = Δu. Начальное воздействие 0.1 — пробное.'

    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
