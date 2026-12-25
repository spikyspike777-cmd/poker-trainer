"""Покрытие источников префлопа по формату и структуре стола, не доля оптимальных ходов."""
import argparse,json
from pathlib import Path
from collections import Counter
from poker_coach import coach,preflop_gto
from poker_coach.session import positions
from poker_coach.state import GameState,Contest,TablePlayer,PreflopLine as L
from poker_coach.calculation import Calculation

def fixture(n,depth,kind,format="кэш",ante=0.):
    order=positions(n)
    sb="BTN" if n==2 else "SB"
    hero=sb if kind=="первое слово" else "BB"
    line={"первое слово":"","лимп":f"{sb}/call","сквиз":"CO/2.5bb/BTN/call","3-бет":f"BB/2.0bb/{sb}/6.0bb",
          "4-бет":f"{sb}/2.0bb/BB/5.0bb/{sb}/10.0bb"}[kind]
    if kind=="3-бет": # Hero opened on the button and faces a reraise by the BB.
        hero=sb;line=f"{sb}/2.0bb/BB/6.0bb"
    by={p:(.5 if p==sb else 1. if p=="BB" else 0.) for p in order}
    active={"BB",sb}
    high=1.
    for p,k in zip(line.split("/")[::2],line.split("/")[1::2]):
        active.add(p)
        if k.endswith("bb"):high=float(k[:-2]);by[p]=high
        elif k=="call":by[p]=high
    # In a squeeze fixture the SB already folded after posting the blind.
    if kind=="сквиз":active={"CO","BTN","BB"}
    seq=[hero,*sorted(active-{hero},key=lambda p:-by[p]),*[p for p in order if p not in active]]
    ledger=Contest(tournament=format!="кэш",payouts=([70,30] if format=="ICM" else []),ante=ante,
                   players=[TablePlayer(name="Игрок "+str(i+1),pos=p,active=p in active,
                       stack=max(0.,depth-by[p]-(ante if p=="BB" else 0)),bet=by[p],ante_paid=ante if p=="BB" else 0.) for i,p in enumerate(seq)])
    return GameState(hero_cards="As Kd",hero_pos=hero,preflop_line=L.UNOPENED if not line else L.OTHER,
                     preflop_actions=line,pot=sum(by.values())+ante,stack=ledger.players[0].stack,to_call=high-by[hero],
                     hero_invested=by[hero],preflop_table=ledger,calculation=Calculation(mode="fast"))
def run():
    rows=[]
    for n in (2,6,9):
        for depth in (10,12,20,40,65,100):
            for kind in (["первое слово","лимп","3-бет","4-бет"]+(["сквиз"] if n>2 else [])):
                if kind=="4-бет" and depth==10:continue
                s=fixture(n,depth,kind);a=coach.analyze(s)
                rows.append(dict(seats=n,depth=depth,line=kind,pos=s.hero_pos,source=a.source,engine=a.preflop_context.get("engine"),
                                 match=a.preflop_context.get("matched"),action=a.action,amount=a.amount,unit=a.ev_unit,measured_actions=len(a.all_actions)))
    examples=[]
    for fmt in ("кэш","турнир по фишкам","ICM"):
        for ante in (0.,1.):
            a=coach.analyze(fixture(6,12,"первое слово",fmt,ante))
            examples.append(dict(format=fmt,ante=ante,actions=a.all_actions,raw=a.raw_actions,context=a.preflop_context))
    raw,_=preflop_gto._load();labels=Counter({pos:sum(len(h) for k,h in raw.items() if k.endswith("|"+pos)) for pos in positions(6)})
    return dict(cases=rows,deep_reference_rows_by_position=labels,examples=examples,
                warning="Покрытие маршрутов приложения и числа табличных меток, не доказательство выигрыша. В строках модели предполагаются фиксированные ответы соперника. Обозначение matched относится только к сопоставлению источника.")
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();a.out.write_text(json.dumps(run(),ensure_ascii=False,indent=2)+"\n")
