import json,pytest
from PySide6.QtWidgets import QApplication,QDialog
from PySide6.QtCore import QSettings
from poker_coach import coach,context,opponent_notes as notes,notes_ui,vision_remote,decision_facts
from poker_coach.state import GameState
app=QApplication.instance() or QApplication([])
def source():
    return GameState(hero_cards='2c 3c',board='As Ks Qs Js Ts',hero_pos='BB',villain_pos='BTN',pot=20,stack=4,hero_invested=4,to_call=4,preflop_line='villain_open_hero_call',history=[('river','hero','bet'),('river','villain','raise')],history_amounts=[4,8],scenario_selected=True)
def test_empty_contradictions_multiple_actors_and_facts():
    for text in ('','Часто блефует','Не FOLD 40%','FOLD 40%?','FOLD 40%; FOLD 80%','Игрок2: FOLD 80%', 'Игрок1: VPIP 18%, Игрок2: FOLD 80%'):
        assert notes.facts(text,'Игрок1')[0]==[]
    f,w=notes.facts('BTN: FOLD 40% за 100 рук','BTN');assert len(f)==1 and f[0].sample==100
    st=source();b=context.with_context(st,'test',lambda text,s:notes.as_adjust(f,s));assert b.pot==st.pot and b.hero_cards==st.hero_cards and b.villain_adj.fold_to_bet!=None and st.villain_adj is None
def test_independent_stat_counts_preserve_existing_hud():
    from poker_coach import session_profile as sp
    base={'VPIP':20,'FOLD':90,'HANDS':1000};mixed={**base,'sample_by_stat':{'FOLD':2}}
    old=sp.adjustment([],base,'flop',2,5,'BTN')[0];new=sp.adjustment([],mixed,'flop',2,5,'BTN')[0]
    assert new.range_scale==old.range_scale and new.fold_to_bet<old.fold_to_bet
    unknown=sp.adjustment([],{**base,'sample_by_stat':{'FOLD':None}},'flop',2,5,'BTN')[0];assert unknown.fold_to_bet==pytest.approx(.90)

def test_remote_proof_and_approval_receipt(tmp_path,monkeypatch):
    note='FOLD 40% за 50 рук';rows,_=notes.facts(note,'BTN');body={'facts':[f.model_dump() for f in rows]};seen=[]
    def api(payload):seen.append(payload);return json.dumps(body,ensure_ascii=False)
    monkeypatch.setenv('POKER_VISION_MODEL','test');monkeypatch.setattr(vision_remote,'_request',api)
    assert vision_remote.inspect_notes(note,'BTN')==rows
    assert json.loads(seen[0]['messages'][-1]['content'])=={'player':'BTN','notes':note}
    for key,value in [('percent',45),('sample',999),('player','SB'),('pot',90000)]:
        row=rows[0].model_dump();row[key]=value
        with pytest.raises(ValueError):notes.verified_remote(json.dumps({'facts':[row]}),note,'BTN')
    cfg=QSettings(str(tmp_path/'receipt.ini'),QSettings.Format.IniFormat)
    notes_ui.receipt(cfg,'https://example.test/endpoint','BTN',note)
    rec=json.loads(cfg.value('transfers'));assert rec[0]['host']=='example.test' and note not in cfg.value('transfers')
def test_ui_no_transfer_by_default_and_stable_facts(monkeypatch):
    s=source();w=notes_ui.NotesDialog(None,'Часто блефует','BTN');assert not w.apply.isEnabled()
    monkeypatch.setattr(notes_ui.NotesDialog,'exec',lambda _:QDialog.DialogCode.Rejected)
    assert notes_ui.choose(None,'FOLD 40%','BTN')==[]
    assert context.with_context(s,'FOLD 40%',lambda text,st:notes.as_adjust(notes_ui.choose(None,text,'BTN'),st)) is s
    a=coach.analyze(s,fast=True);facts=decision_facts.explain(s,a);assert any('16.7%' in line for line in facts) and any('8 BB' in line for line in facts)
    a.sensitivity=['Банк +10% → колл'];assert any('отдельно не измерялось' in line for line in decision_facts.explain(s,a))
