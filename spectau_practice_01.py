"""СпецТАУ Практическая1. Вариант 11: задачи 1.14, 2.15, 3.16

Запуск: python spectau_practice_01.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/spectau_practice_01/.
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

    # Практическая1: задачи 1.14, 2.15, 3.16.
    tt=np.linspace(0,5,1001);yy=2/75*np.exp(-tt)-1/15*np.exp(-16*tt)+1/25*np.exp(-26*tt)
    plt.figure(figsize=(7,3));plt.plot(tt,yy);plt.xlabel('t, с');plt.ylabel('y(t)');figsave('pr1_ode')
    om=np.logspace(-2,4,1500);F=(1+.25j*om)/((1+.02j*om)*(1+.016j*om))*np.exp(-.025j*om)
    phase=np.arctan(.25*om)-np.arctan(.02*om)-np.arctan(.016*om)-.025*om
    fig,ax=plt.subplots(2,1,figsize=(7,5));ax[0].semilogx(om,20*np.log10(abs(F)));ax[0].set_ylabel('L, дБ');ax[1].semilogx(om,phase*180/np.pi);ax[1].set_ylabel('φ, град');ax[1].set_xlabel('ω, рад/с');figsave('pr1_bode')
    csvsave('pr1_frequency',['omega','Re_W','Im_W','A','phase_rad'],np.c_[om,F.real,F.imag,abs(F),phase])
    R['pr1']={'ymax':max(yy),'tymax':tt[np.argmax(yy)]}


    # Точные аналитические ответы, включая символические параметры задачи 3.16.
    R['pr1']['task_1_14_solution']='y(t)=2/75*exp(-t)-1/15*exp(-16*t)+1/25*exp(-26*t)'
    R['pr1']['task_2_15_amplitude']='sqrt((1+0.0625*w^2)/((1+0.0004*w^2)*(1+0.000256*w^2)))'
    R['pr1']['task_2_15_phase_rad']='atan(0.25*w)-atan(0.02*w)-atan(0.016*w)-0.025*w'
    R['pr1']['task_3_16_impulse']='w(t)=k*t/T^2, t>=0; 0 при t<0'
    R['pr1']['task_3_16_step']='h(t)=k*t^2/(2*T^2), t>=0; 0 при t<0'
    def impulse_response(t, gain, time_constant):
        if time_constant == 0: raise ValueError('T должно отличаться от нуля')
        t=np.asarray(t,dtype=float)
        return np.where(t>=0,gain*t/time_constant**2,0.)
    def step_response(t, gain, time_constant):
        if time_constant == 0: raise ValueError('T должно отличаться от нуля')
        t=np.asarray(t,dtype=float)
        return np.where(t>=0,gain*t*t/(2*time_constant**2),0.)
    csvsave('pr1_ode',['t','y'],np.c_[tt,yy])

    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
