"""СпецТАУ ЛР3. Устойчивость, вариант 11; критического T нет при фиксированных коэффициентах

Запуск: python spectau_lab_03_stability.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/spectau_lab_03_stability/.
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

    # СпецТАУ ЛР3: отрицательная единичная обратная связь.
    deno=[1,-.03,-.5];numo=[-.1,-.07,0];denc=[.9,-.10,-.5]
    theta=np.linspace(0,np.pi,2001);z=np.exp(1j*theta);D=np.polyval(denc,z);Wz=np.polyval(numo,z)/np.polyval(deno,z)
    phi=np.unwrap(np.angle(D));R['t3']={'open_poles':np.roots(deno),'closed_poles':np.roots(denc),'arg_change':phi[-1]-phi[0],'W1':Wz[0],'Wminus1':Wz[-1],'max_abs_W':max(abs(Wz))}
    fig,ax=plt.subplots(1,2,figsize=(8,3.4));ax[0].plot(D.real,D.imag);ax[0].plot(0,0,'ro');ax[0].set_title('Михайлов: D(exp(jθ))');ax[1].plot(Wz.real,Wz.imag);ax[1].plot(Wz.real,-Wz.imag,ls='--');ax[1].plot(-1,0,'rx');ax[1].set_title('Найквист: W(exp(jθ))')
    for xax in ax:xax.set_xlabel('Re');xax.set_ylabel('Im');xax.axhline(0,color='gray',lw=.5);xax.axvline(0,color='gray',lw=.5)
    figsave('t3')
    csvsave('t3_hodographs',['theta','omega_T004','D_re','D_im','W_re','W_im'],np.c_[theta,theta/.04,D.real,D.imag,Wz.real,Wz.imag])


    R['t3']['open_transfer_num'] = numo
    R['t3']['open_transfer_den'] = deno
    R['t3']['closed_transfer_num'] = numo
    R['t3']['closed_transfer_den'] = denc
    R['t3']['critical_T'] = None
    R['t3']['explanation'] = 'При фиксированных коэффициентах T меняет только масштаб частоты. Полюса не зависят от T; критического T нет.'

    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
