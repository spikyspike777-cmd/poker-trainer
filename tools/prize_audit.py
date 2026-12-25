"""Воспроизводимые маленькие турниры. python -m tools.prize_audit [отчёт.json] [диалог.png]."""
import json,sys
from pathlib import Path
from poker_coach.state import Contest,TablePlayer
from poker_coach.tournament import bounty_ledger,field_icm,risk_premium

def fixture():
    return Contest(players=[TablePlayer(name='A',pos='BTN',stack=10),TablePlayer(name='B',pos='BB',stack=0,bet=10)],other_stacks=[10],payouts=[70,30],tournament=True)
def audit():
    t=fixture()
    heads=[9,20,7];rows=[]
    for rule,rate in [('fixed',0),('progressive',0),('progressive',.5),('progressive',1)]:
        ledger=bounty_ledger([60,0,110],[20,50,100],[0,1,2],[8,2,6],heads,rate,rule)
        rows.append(dict(rule=rule,rate=rate,**{k:v.tolist() for k,v in ledger.items()}))
    field=tuple([10]*30);pay=(70,30);estimate,bounds,n=field_icm(field,pay,field)
    return dict(bounty=rows,risk=risk_premium(t,10),large=dict(players=30,payouts=pay,expected=sum(pay)/30,estimate=estimate,interval95=bounds,samples=n),assumptions='ICM; большие поля: одинаковые случайные числа для альтернатив. Интервал относится к одной выплате. Будущие баунти приближены долей фишек; баунти внешних игроков не моделируются.')
if __name__=='__main__':
    data=json.dumps(audit(),ensure_ascii=False,indent=2)
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(data+'\n')
    else:print(data)
    if len(sys.argv)>2:
        from PySide6.QtWidgets import QApplication,QDialog,QVBoxLayout
        from poker_coach.analysis_ui import TournamentFields
        app=QApplication.instance() or QApplication([]);t=fixture();d=QDialog();d.setWindowTitle('Турнир — проценты и другие столы');layout=QVBoxLayout(d)
        layout.addWidget(TournamentFields(True,0,t.payouts,config=t));d.resize(610,420);d.show();app.processEvents();assert d.grab().save(sys.argv[2])
