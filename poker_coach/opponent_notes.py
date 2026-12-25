"""Дословные наблюдения. Без вывода статистики из качественных эпитетов."""
import re
from typing import Literal
from pydantic import BaseModel,ConfigDict,Field
from .profile import Adjust

class Fact(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    player:str=Field(min_length=1,max_length=120)
    stat:Literal['VPIP','FOLD','AGG','3BET']
    percent:float=Field(ge=0,le=100)
    sample:int|None=Field(ge=1,le=10000000)
    quote:str=Field(min_length=1,max_length=300)
class Proposal(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    facts:list[Fact]=Field(max_length=32)
LABELS={'VPIP':r'VPIP|ВПИП','FOLD':r'FOLD(?:\s+TO\s+(?:C?BET))?|фолд(?:ит)?\s+на\s+ставку','AGG':r'AGG|агрессия','3BET':r'3\s*[-–]?\s*(?:BET|БЕТ)'}
SAMPLE=re.compile(r'(?:\b(?:за|из|на|over|in)\s+(\d+)\s*(?:рук\w*|раздач\w*|hands?)|\b(?:hands|рук|раздач)\s*[:=]\s*(\d+))',re.I)
def facts(text,player):
    if len(text)>8000:raise ValueError('Заметка длиннее 8000 символов.')
    found=[];issues=[]
    for clause in re.split(r'[;\n]+',text):
        quote=clause.strip()
        if not quote:continue
        if len(quote)>300:issues.append('Длинную строку разделите точкой с запятой.');continue
        if re.search(r'\?|\b(?:не|нет|возможно|наверное|кажется|вероятно|если|думаю|not|maybe|if|ignore|set|подмени|замени|измени|установи|игнорируй)\b',quote,re.I):issues.append('Неутверждённая или условная заметка: '+quote);continue
        labels={player.casefold(),'соперник','оппонент','vpip','fold','agg','3bet','впип','агрессия','фолд на ставку','3-бет'}
        tags=re.findall(r'(?:^|[,.;]\s*)\s*([\w@ -]{1,60}):\s*',quote)
        if any(tag.strip().casefold() not in labels for tag in tags):issues.append('Указан другой или неоднозначный игрок: '+quote);continue
        lead=re.match(r'^([\w@. -]{1,60}):\s*',quote)
        if not lead and not re.match(r'^\s*(?:'+('|'.join(LABELS.values()))+r')\b',quote,re.I):issues.append('Качественная или неподписанная заметка: «'+quote+'». Процент не выводится.');continue
        if lead and lead.group(1).strip().casefold() not in {player.casefold(),'соперник','оппонент','vpip','fold','agg','3bet','впип','агрессия','фолд на ставку','3-бет'}:
            issues.append('Заметка о другом игроке: '+lead.group(1));continue
        samples={int(a or b) for a,b in SAMPLE.findall(quote)}
        if len(samples)>1 or (samples and not 1<=next(iter(samples))<=10000000):issues.append('Неоднозначная выборка: '+quote);continue
        for key,expr in LABELS.items():
            for m in re.finditer(r'(?<![\w-])(?:'+expr+r')\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*%',quote,re.I):
                value=float(m[1].replace(',','.'))
                if value>100:issues.append('Процент вне диапазона: '+m[0]);continue
                found.append(Fact(player=player,stat=key,percent=value,sample=next(iter(samples),None),quote=quote))
    bad={stat for stat in LABELS if len({(f.percent,f.sample) for f in found if f.stat==stat})>1}
    if bad:issues.append('Противоречивые значения: '+', '.join(sorted(bad)))
    rows=list({(f.stat,f.percent,f.sample):f for f in found if f.stat not in bad}.values())
    if not rows and text.strip() and not issues:issues.append('Точных процентов нет. Качественная заметка не изменяет численные параметры.')
    return rows,issues

def verified_remote(content,text,player):
    proposed=Proposal.model_validate_json(content).facts;allowed,issues=facts(text,player)
    for f in proposed:
        if f.quote not in text or f not in allowed:raise ValueError('Нет дословного подтверждения статистики, игрока или выборки.')
    if len({f.stat for f in proposed})!=len(proposed):raise ValueError('Повторяющиеся утверждения.')
    return proposed

def as_adjust(rows,state):
    from . import session_profile
    if not rows:return None
    original=state.villain_adj.model_copy(deep=True) if state.villain_adj else Adjust()
    for f in rows:
        # Используется тот же консервативный HUD; разные явные выборки не сливаются.
        hud={f.stat:f.percent}
        if f.sample is not None:hud['HANDS']=f.sample
        a=session_profile.adjustment([],hud,state.street,state.to_call,state.pot,state.villain_pos or 'BB')
        # В профиле adjustment возвращает пару (поправка, сведения).
        if isinstance(a,tuple):a=a[0]
        field={'VPIP':'range_scale','AGG':'bluff_scale','FOLD':'fold_to_bet','3BET':'three_bet'}[f.stat]
        samples={r.sample for r in rows}
        if len(samples)==1 and f.sample is not None:original.hands=f.sample
        setattr(original,field,getattr(a,field));original.notes.append(f'{f.stat} {f.percent:g}%: «{f.quote}»')
    return original
