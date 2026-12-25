"""Frozen offline test cases. Held-out rows are for evaluation, not tuning."""
from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import random
from pathlib import Path

import eval7
from poker_coach import ranges
from poker_coach.state import PreflopLine as L

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "quality_cases"
SEEDS = {"development": 2026122503, "heldout": 629341}
COUNTS = {"development": (100,50,50), "heldout": (40,20,20)}
TEXTURES = ("dry","connected","paired","monotone")
def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()
def texture(board):
    ranks=sorted({x//4 for x in board[:3]}); suits={x%4 for x in board[:3]}
    if len(ranks)<3: return "paired"
    if len(suits)==1: return "monotone"
    if ranks[-1]-ranks[0]<=4: return "connected"
    return "dry"

def board_key(board):
    return min((tuple(sorted(x//4*4+p[x%4] for x in board[:3])),tuple(x//4*4+p[x%4] for x in board[3:]))
               for p in itertools.permutations(range(4)))

def generate(split, taken=None):
    taken = taken if taken is not None else set()
    seed=SEEDS[split]
    deck=eval7.Deck().cards
    for street,n in zip((3,4,5),COUNTS[split],strict=True):
        for i in range(n):
            rng=random.Random(seed*10000+street*1000+i)
            wanted=TEXTURES[i%4]
            while True:
                board=rng.sample(range(52),street)
                key=board_key(board)
                if texture(board)==wanted and key not in taken:
                    taken.add(key);break
            app=i%5==1
            three=i%3==1
            players=(("BB","BTN",L.HERO_3BET_VILLAIN_CALL if three else L.VILLAIN_OPEN_HERO_CALL),
                     ("BTN","BB",L.VILLAIN_3BET_HERO_CALL if three else L.HERO_OPEN_VILLAIN_CALL))
            hands=[];weights=[]
            for pos,opp,line in players:
                if app:
                    hs,ws,_=ranges.start_weighted(line,pos,opp)
                    pool=sorted((sorted([a.rank*4+a.suit,b.rank*4+b.suit]),round(float(w),6))
                                for (a,b),w in zip(hs,ws) if w>0 and a not in [deck[k] for k in board] and b not in [deck[k] for k in board])
                    sample=rng.sample(pool,min(24,len(pool)))
                else:
                    hs=list(itertools.combinations(sorted(set(range(52))-set(board)),2))
                    sample=[(list(h),rng.randint(2,10)/10) for h in rng.sample(hs,8)]
                hands.append([h for h,w in sample]);weights.append([w for h,w in sample])
            pot=32 if three else 12
            spr=(1.5,3.0,6.0,1.5,3.0,6.0)[(i//4+i)%6]
            # With fractional BB on the first street, a mismatch in rounding is
            # recorded rather than hidden by rounding EVs or nearest-action matching.
            bet=pot*.5; maximum=pot*spr
            probe=(i//4+i)%4
            target=min(3*bet,maximum)
            if target>.6*maximum:target=maximum
            path=([],[["check",0]],[[("allin" if bet==maximum else "bet"),bet]],
                  [["bet",bet],["allin" if target==maximum else "raise",target]])[probe]
            yield dict(id=f"{split}-{street}-{i:03}",board=board,oop=hands[0],ip=hands[1],w_oop=weights[0],w_ip=weights[1],
                       pot=pot,stack=maximum,street_sizes="50%",river_sizes="50%",raises="3x",future_raises="",
                       max_iters=96,target_pct=.2,probe=path,audit=True,audit_caps=True,add_allin=1.5,rake_pct=5.0 if i%7==3 else 0.,
                       cap_bb=2,texture=wanted,spr=spr,range_source="sampled-app-weighted" if app else "random-weighted",
                       preflop="3bet" if three else "single-raise",split=split,seed=seed)

def write_sets():
    DATA.mkdir(exist_ok=True)
    taken=set()
    for split in SEEDS:
        groups={n:[] for n in (3,4,5)}
        for job in generate(split,taken):groups[len(job["board"])].append(job)
        for street,rows in groups.items():
            dest=DATA/f"{split}-{street}.jsonl.gz"
            with dest.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as out:
                for row in rows:out.write(encode(row)+b"\n")

def suite(split):
    for street in (3,4,5):
        with gzip.open(DATA/f"{split}-{street}.jsonl.gz","rt") as f:
            yield from map(json.loads,f)

if __name__=="__main__":
    write_sets()
