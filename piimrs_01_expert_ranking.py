"""ПИИМРС №1. Экспертные оценки, вариант 11

Запуск: python piimrs_01_expert_ranking.py
Зависимости: numpy, scipy, matplotlib.
Числа, таблицы и графики сохраняются в results/piimrs_01_expert_ranking/.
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

    # ПИИМРС 1: парные сравнения, исходный лист В11.
    # Исходные матрицы листа В11 встроены: внешний Excel не нужен.
    mats=np.array([[[0.0, -1.0, 1.0, -1.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.0, -1.0, -1.0], [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, -1.0, 0.0, -1.0, -1.0], [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]], [[0.0, -1.0, 1.0, -1.0, 1.0, 1.0], [1.0, 0.0, -1.0, 0.0, -1.0, -1.0], [-1.0, 1.0, 0.0, 1.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.0, -1.0, -1.0], [-1.0, 1.0, -1.0, 1.0, 0.0, 0.0], [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0]], [[0.0, -1.0, 0.0, -1.0, 1.0, 0.0], [1.0, 0.0, -1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [1.0, 0.0, -1.0, 0.0, 0.0, -1.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]]],dtype=float)
    Q=mats.mean(axis=0); scores=mats.sum(axis=2); avg=Q.sum(axis=1)
    ranks=np.array([stats.rankdata(-v,method='average') for v in scores]); sums=ranks.sum(axis=0)
    tie=sum(sum(n**3-n for n in np.unique(v,return_counts=True)[1] if n>1) for v in ranks)
    S=sum((sums-10.5)**2); W=12*S/(9*(216-6)-3*tie)
    cycles=[]
    for i,j,k in itertools.combinations(range(6),3):
        if (Q[i,j]>0 and Q[j,k]>0 and Q[k,i]>0) or (Q[j,i]>0 and Q[k,j]>0 and Q[i,k]>0):cycles.append([i+1,j+1,k+1])
    thresholds=[]
    for d in [0,1/3,2/3]:
        U=np.where(Q>d+1e-10,1,np.where(Q<-d-1e-10,-1,0)); reach=U>0
        for k in range(6):reach|=reach[:,k,None]&reach[None,k,:]
        thresholds.append({'delta':d,'U':U,'acyclic':not np.trace(reach)})
    R['p1']={'matrices':mats,'Q':Q,'scores':scores,'avg':avg,'ranks':ranks,'sum_ranks':sums,'W':W,'D':np.sum(Q*Q)/30,'cycles':cycles,'thresholds':thresholds}
    csvsave('p1_preferences',['factor','E1_score','E2_score','E3_score','mean_score','sum_ranks'],np.column_stack([np.arange(1,7),scores.T,avg,sums]))
    plt.figure(figsize=(7,3));plt.bar(np.arange(1,7),avg);plt.xticks(range(1,7),['X'+str(i) for i in range(1,7)]);plt.ylabel('Среднее суммарное предпочтение');figsave('p1')


    (OUT/'results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=pack),encoding='utf-8')
    print(json.dumps(R,ensure_ascii=False,default=pack,indent=2))
    print('Результаты сохранены:',OUT)


if __name__ == '__main__':
    main()
