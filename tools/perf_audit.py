"""Сквозной профиль: отдельный процесс/БД для каждой пары cold → warm; один синтетический ривер."""
import argparse,contextlib,json,os,platform,random,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
def measure(mode):
    import resource
    from collections import Counter
    from PySide6.QtWidgets import QApplication
    app=QApplication.instance() or QApplication([])
    from poker_coach import coach,ranges,calc,session,vision
    from poker_coach.solver import storage,rust_cfr as rust
    from poker_coach.ui_widgets import advice_html
    from poker_coach.ui import CoachPanel
    from poker_coach.state import GameState
    from poker_coach.calculation import Calculation
    from tools.vision_bench import make_table,SEEN_FONTS
    p=CoachPanel('Решение','');p.show();app.processEvents()
    s=GameState(scenario_selected=True,hero_cards='2c 3c',board='As Ks Qs Js Ts',hero_pos='BB',villain_pos='BTN',pot=20,stack=4,hero_invested=4,to_call=4,preflop_line='villain_open_hero_call',history=[('river','hero','bet'),('river','villain','raise')],history_amounts=[4,8],calculation=Calculation(mode=mode,disk_cache=True))
    img=vision.qimage_to_array(make_table(random.Random(9127),SEEN_FONTS)[0]);stats=Counter()
    def wrap(obj,name,key):
        orig=getattr(obj,name)
        def timed(*a,**kw):
            t=time.perf_counter();val=orig(*a,**kw);stats[key]+=time.perf_counter()-t
            if key=='native_total' and hasattr(obj,'last_timing'):
                tree,cfr=obj.last_timing();stats['tree']+=tree;stats['iterations']+=cfr
            return val
        setattr(obj,name,timed)
    for obj,name,key in [(ranges,'flop_ranges','range_prior'),(ranges,'villain_range','range_posterior'),(calc,'equity_vs_range','equity'),(rust.solver_rs,'solve','native_total'),(session,'restore_analysis','cache_decode')]:wrap(obj,name,key)
    with tempfile.TemporaryDirectory() as tmp:
        storage.location=lambda:Path(tmp)/'decisions.db';rows=[]
        for phase in ('cold','warm'):
            stats.clear();t=time.perf_counter();vision.read(img);ocr=time.perf_counter()-t
            t=time.perf_counter();preview=coach.analyze(s,heuristic=True);pre=time.perf_counter()-t
            t=time.perf_counter();answer=coach.analyze(s);final=time.perf_counter()-t
            t=time.perf_counter();p.show_analysis(answer);app.processEvents();render=time.perf_counter()-t
            rows.append(dict(mode=mode,phase=phase,ocr=ocr,preview=pre,solve=final,final_from_submit=pre+final+render,render=render,rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,stage=dict(stats),action=answer.action,ev={k:v for k,to,f,v in answer.all_actions},cached='из кэша' in answer.source))
    return rows
def audit(out,n):
    rows=[]
    for mode in ('fast','standard','accurate','maximum'):
        for i in range(n):
            data=subprocess.check_output([sys.executable,'-m','tools.perf_audit','--worker',mode],env=dict(os.environ,QT_QPA_PLATFORM='offscreen',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='2'),text=True)
            rows.extend(json.loads(data.strip().splitlines()[-1]))
            Path(out).write_text(json.dumps(dict(rows=rows),ensure_ascii=False)+'\n')
    groups=[]
    for mode in ('fast','standard','accurate','maximum'):
        for phase in ('cold','warm'):
            block=[r for r in rows if r['mode']==mode and r['phase']==phase]
            groups.append(dict(mode=mode,phase=phase,n=len(block),**{k:dict(median=float(np.median([r[k] for r in block])),p95=float(np.percentile([r[k] for r in block],95))) for k in ('preview','solve','final_from_submit','render','ocr','rss_mib')}))
    from poker_coach.solver.rust_cfr import solver_rs
    cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),platform.processor())
    return dict(cpu=cpu,platform=platform.platform(),revision=solver_rs.SOLVER_REVISION,pairs=n,hardware='CPU, два потока Rayon; GPU не измерялся',scope='Время с кнопки: быстрый эвристический ответ + финал + отрисовка Qt. OCR измерен отдельно на одном анонимном кадре. RSS — high-water процесса, не сумма стадий. Явно выбран сценарий без перебора неизвестных прошлых улиц. Узкий контроль ривера не предсказывает скорость флопа. Вложенные стадии не суммировать.',groups=groups,rows=rows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--worker');a.add_argument('--pairs',type=int,default=5);a.add_argument('--out');ns=a.parse_args()
    if ns.worker:print(json.dumps(measure(ns.worker)))
    else:Path(ns.out).write_text(json.dumps(audit(ns.out,ns.pairs),ensure_ascii=False,indent=2)+'\n')
