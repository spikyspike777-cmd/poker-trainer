from collections import Counter
import itertools
import random

import eval7
import pytest
from poker_coach.calculation import Calculation
from poker_coach.solver import RustCFR
from poker_coach.solver.base import ActionFreq, SolverResult
from poker_coach.solver.public_chance import evidence, texture_sample

def cards(s):return [eval7.Card(x) for x in s.split()]


@pytest.mark.parametrize("flop,hand,villain",[("Qs Jh 2s","As Ks","Ac Ad"),("Ac Ad 7c","7h 7d","Kc Qc"),("9h 8h Th","Js Qs","Ah 3h")])
def test_exact_ordered_45_by_44_and_blocker_mass(flop,hand,villain):
    board=cards(flop); used=set(board+cards(hand)+cards(villain))
    s=RustCFR(flop_cards=49,flop_sampling="texture")
    shows,nodes,continuations,weights,_=s._layout(board)
    observed=Counter(tuple(map(str,b[-2:])) for b in shows if not used.intersection(b[-2:]))
    expected=set(itertools.permutations([str(c) for c in eval7.Deck().cards if c not in used],2))
    assert len(shows)==49*48 and len(expected)==45*44 and observed==dict.fromkeys(expected,1)
    mass=sum(weights[0]*weights[i+1] for i,t in enumerate(nodes[0]) for j in continuations[i+1] if not used.intersection(shows[j][-2:]))
    assert mass==pytest.approx(1)


def test_same_inclusion_for_all_cards_in_unequal_texture_groups():
    board=cards("Qs Jh 2s")
    class Phase:
        def __init__(self,x):self.x=x
        def random(self):return .5
        def randrange(self,n):return self.x
    deck=[c for c in eval7.Deck().cards if c not in board]
    counts=Counter(c for phase in range(len(deck)) for c in texture_sample(board,deck,7,Phase(phase)))
    assert set(counts.values())=={7}
    for c in deck[:3]:
        rest=[x for x in deck if x!=c]
        counts=Counter(x for phase in range(len(rest)) for x in texture_sample(board+[c],rest,7,Phase(phase)))
        assert set(counts.values())=={7}


def result(*values):
    return SolverResult([ActionFreq(k,x,0,v) for (k,x),v in zip([("check",0),("bet",4),("bet",8)],values)],0.5)

def test_all_legal_alternatives_and_independent_seed_uncertainty():
    pilot=result(5,4,-1)
    assert evidence(pilot,[result(5,4,8)]*3,20)["status"]=="не хватает выборки"
    assert evidence(pilot,[result(5,4,1)]*3,20)["status"].startswith("лидер по EV")
    assert evidence(pilot,[result(5,4.93,2)]*3,20)["status"]=="ходы близки"
    assert evidence(pilot,[result(5,4,3),result(2,7,3),result(4,3,7)],20)["status"]=="не хватает выборки"
    assert evidence(pilot,[result(5,4)]*3,20)["status"]=="деревья различаются"


def test_mode_switch_is_opt_in():
    normal=RustCFR.for_mode("fast")
    candidate=normal.configured(Calculation(mode="fast",flop_texture=True))
    assert normal.flop_sampling=="balanced" and candidate.flop_sampling=="texture"
    assert candidate.configured(Calculation(mode="fast")).flop_sampling=="balanced"
