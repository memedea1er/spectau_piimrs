"""СпецТАУ ЛР2. Разностная система, вариант 2 = 11 mod 9

Запуск: python spectau_lab_02_difference_system.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/spectau_lab_02_difference_system/.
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

    # СпецТАУ ЛР2: схема варианта2, четыре входа и FIR-свёртка.
    n=np.arange(201);inputs=[(n==0).astype(float),np.ones(201),np.cos(2*np.pi*.01*n),np.cos(np.pi*n)]
    b=[0,0,.4];a=[1,.5,-.2];outs=[signal.lfilter(b,a,v) for v in inputs]
    fig,axes=plt.subplots(2,2,figsize=(8,5))
    for ax,v,title in zip(axes.flat,outs,['Импульс','Ступень','cos(0,02πk)','cos(πk)']):ax.plot(n,v);ax.set_title(title);ax.set_xlabel('k')
    figsave('t2_responses')
    imp=np.array([.25,-.75,.75,.25]);xx=(n>=1)-.75*(n>=2);conv=np.convolve(imp,xx)[:len(n)]
    csvsave('t2_responses',['k','impulse','step','cos_low','cos_pi','FIR_convolution'],np.c_[n,*outs,conv])
    R['t2']={'poles':np.roots(a),'first_samples':np.c_[n[:10],*[v[:10] for v in outs],conv[:10]],'gain_low':signal.freqz(b,a,worN=[.02*np.pi])[1][0],'gain_pi':4/3,'FIR_sumabs':sum(abs(imp))}


    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
