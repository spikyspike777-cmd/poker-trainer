from copy import deepcopy
import math
import pytest
from poker_coach import vision,ui,vision_fields as fields
from poker_coach.table_reader import Seat,select_hand
from PySide6.QtWidgets import QApplication
app=QApplication.instance() or QApplication([])

@pytest.mark.parametrize("raw,blind,unit,want",[("75 ББ",40,"chips",75.),("1 500,00",20,"chips",75.),("1.500,00 €",20,"EUR",75.),("$75 BB",20,"USD",None),(float("nan"),20,"chips",None),(12,float("inf"),"chips",None)])
def test_raw_amount_contract(raw,blind,unit,want):assert fields.amount_bb(raw,blind,unit)==want

def current(**kw):
    d=dict(hero=["As","Kd"],board=["2c","4c","7s"],pot=100,stack=1500,to_call=0,blind=20,
           raw_blind=20,unit="chips",pot_includes_bets=True,hero_pos="BTN",villain_pos="BB")
    return vision.Reading(**(d|kw))
def test_public_form_converts_once_and_rescales_native_amount():
    form=ui.TrainerTab();form.blind.setValue(20);r=current()
    form.apply_reading(r,r.pot);assert form.state().stack==75
    form.blind.setValue(40);assert form.state().stack==37.5 and r.stack==1500
    q=current(unit="BB",stack=75,pot=5);form.apply_reading(q,q.pot)
    assert form.state().stack==75
    form.blind.setValue(50);assert form.state().stack==75
    form.close()
def test_incomplete_image_cannot_generate_an_answer():
    form=ui.TrainerTab();r=current(stack=None,to_call=None,unit=None)
    fields.record(r,"pot",100,"шаблон")
    form.apply_reading(r,100);assert not form.stack.text() and not form.to_call.text()
    with pytest.raises(ValueError):form.state()
    assert len(fields.problems(r))>=3;form.close()
def test_conflicting_native_candidates_require_explicit_confirmation():
    r=current()
    fields.record(r,"pot",10,"локальный OCR",(1,2,3,4),"10",.99,"chips")
    fields.record(r,"pot",110,"локальный OCR",(5,2,3,4),"110",.98,"chips")
    assert fields.conflicts(r)==["pot"] and fields.problems(r)
    r.conflicts_confirmed=True;assert not fields.problems(r)
def test_equal_distance_to_seats_cannot_publish_either_stack():
    def hit(c,x):return vision.CardHit(c,.98,(x-4,9,8,12),x,20,(x-10,0,20,20))
    for order in ([Seat(10,10,90,active=True),Seat(30,10,4,active=True)],[Seat(30,10,4,active=True),Seat(10,10,90,active=True)]):
        r=current(seats=order,cards=[hit("As",18),hit("Kd",22)])
        select_hand(r,r.hero);assert r.stack is None and not any(s.hero for s in r.seats)
