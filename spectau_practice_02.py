"""СпецТАУ Практическая2. Вариант 11; общий ответ для незаданного входа x[k]

Запуск: python spectau_practice_02.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/spectau_practice_02/.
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

    # Практическая2: однозначная система; скалярное уравнение имеет произвольный вход.
    k=np.arange(11);xs=-1/3+.5*2.**k-1/6*(-2.)**k;ys=4/3-2.**k-1/3*(-2.)**k
    # y[k]= -4 x[k-1], эквивалентная формула выше.
    assert np.allclose(xs[1:],1-ys[:-1]);assert np.allclose(ys[1:],-4*xs[:-1])
    R['pr2']={'table':np.c_[k,xs,ys]};csvsave('pr2_system',['k','x','y'],np.c_[k,xs,ys])

    # В скалярном задании известен только x[0]=1. Общее решение для заданного массива входа.
    def scalar_solution(x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=1 or len(x)<2 or not np.isclose(x[0],1):
            raise ValueError('Нужен одномерный вход длиной >=2 с x[0]=1')
        ans=np.empty(len(x));ans[0]=1.
        for k in range(1,len(x)):
            ans[k]=2.5*2**k-3**k+sum(2**(k-m-1)*x[m] for m in range(1,k))
        return ans
    R['pr2']['scalar_general_solution']='y[0]=1; y[k]=5/2*2^k-3^k+sum(2^(k-m-1)*x[m], m=1..k-1), k>=1'
    R['pr2']['warning']='x[k] при k>0 не задан. Импульс и ступень ниже — два примера, не восстановленный вход.'
    for label,inp in [('impulse',np.r_[1.,np.zeros(10)]),('step',np.ones(11))]:
        answer=scalar_solution(inp)
        assert np.isclose(answer[1],2)
        assert np.allclose(answer[2:]-5*answer[1:-1]+6*answer[:-2],inp[1:-1]-3*inp[:-2])
        R['pr2']['scalar_example_'+label]=answer
        csvsave('pr2_scalar_'+label,['k','x','y'],np.c_[k,inp,answer])
    plt.figure(figsize=(7,3));plt.plot(k,xs,'o-',label='x[k]');plt.plot(k,ys,'s-',label='y[k]');plt.xlabel('k');plt.legend();figsave('pr2_system')

    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
