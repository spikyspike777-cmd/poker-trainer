"""Исправление ранее подтвержденной ставки: атомарный replay в новой версии."""
from copy import deepcopy
import json

def install(db):
    db.execute('CREATE TABLE IF NOT EXISTS frame_asof(id INTEGER PRIMARY KEY,frame INTEGER,barrier INTEGER,data TEXT)')
    db.execute('CREATE INDEX IF NOT EXISTS frame_asof_lookup ON frame_asof(frame,barrier,id)')
    db.execute("""CREATE TABLE IF NOT EXISTS hand_revisions(
      id INTEGER PRIMARY KEY AUTOINCREMENT,hand INTEGER NOT NULL,changed_frame INTEGER NOT NULL,
      previous TEXT NOT NULL,active INTEGER NOT NULL DEFAULT 1,created TEXT DEFAULT CURRENT_TIMESTAMP)""")

def protect(db,ids):
    barrier=db.execute('SELECT coalesce(max(id),0)+1 FROM frames').fetchone()[0]
    for fid in ids:db.execute('INSERT INTO frame_asof(frame,barrier,data) SELECT id,?,data FROM frames WHERE id=?',(barrier,fid))

def revise(journal,hand,frame,amount):
    from . import session as m
    db=journal.db;rows=db.execute("SELECT id,caption,data,report FROM frames WHERE hand=? ORDER BY id",(hand,)).fetchall()
    ids=[r['id'] for r in rows]
    if frame not in ids or ids.index(frame)==0:raise ValueError("Выберите кадр с подтверждённой ставкой.")
    idx=ids.index(frame);state=lambda j:json.loads(rows[j]['data']);current=state(idx-1)
    edits = []
    for j in range(idx,len(rows)):
        orig=state(j);before=state(j-1);old=before['events'];all_events=orig['events']
        if all_events[:len(old)]!=old or any(e.get('backfill') for e in all_events[len(old):]):
            raise ValueError("В этой ветке есть нереконструируемая ретроправка. Исходная история сохранена.")
        new=all_events[len(old):];result=deepcopy(current)
        if j==idx and (len(new)!=1 or new[0]['kind'] not in ('bet','raise','blind')):
            raise ValueError("Выберите отдельный кадр подтверждённой ставки или рейза.")
        if orig.get('observation')!=before.get('observation'):
            raise ValueError("Дальше есть независимый снимок. Его числа нельзя молча заменить. Сверьте кадр или сделайте копию раздачи.")
        if orig['board']!=before['board'] or orig['cards']!=before['cards']:
            m.change_cards(result,orig['cards'],orig['board'])
        if new:
            for e in new:
                k=e['kind']
                if k=='refund':continue
                if k not in m.MOVES:raise ValueError("Неизвестный тип подтверждения")
                m.action(result,e['i'],k,amount if j==idx else e['to'])
                event=result['events'][-1]
                for field in ('source','observation'):
                    if field in e:event[field]=e[field]
                if j==idx:event['corrected']=True
        elif orig['pot']!=before['pot'] and orig['board']==before['board']:
            raise ValueError("Между действиями банк был исправлен вручную; для этого кадра нужна отдельная сверка.")
        for k in ('line','tournament','payouts','ante','other_stacks','assumed_count','assumed_stack','bounty_model','immediate_fraction','pins','hero','villain','blind'):
            if before.get(k)!=orig.get(k):result[k]=deepcopy(orig[k])
        for a,b,out in zip(before['seats'],orig['seats'],result['seats']):
            for k in ('name','pos','bounty','show','seat_id','player_id'):
                if k in b and a.get(k)!=b[k]:out[k]=deepcopy(b[k])
            if not new and orig['board']==before['board'] and any(a.get(k)!=b.get(k) for k in ('stack','bet','active')):
                raise ValueError("Обнаружена независимая правка места. Сверьте её перед пересчётом.")
        result['advice_stale']=True
        edits.append((rows[j],result));current=result
    backup=[dict(id=r['id'],data=r['data'],caption=r['caption'],report=r['report']) for r,_ in edits]
    with db:
        protect(db,[r['id'] for r,_ in edits])
        rid=db.execute("INSERT INTO hand_revisions(hand,changed_frame,previous) VALUES(?,?,?)",
             (hand,frame,json.dumps(backup,ensure_ascii=False))).lastrowid
        for r,state in edits:
            state['revision']=rid
            caption = r["caption"]
            original = json.loads(r["data"])
            # Update auto-generated amounts on both the edited bet and subsequent calls.
            # Keep custom labels on manually named frames intact.
            if original["events"] and original["events"][-1]["kind"] in m.MOVES:
                if caption == m.action_caption(original, original["events"][-1]):
                    caption = m.action_caption(state, state["events"][-1])
            db.execute(
                "UPDATE frames SET data=?,caption=?,report=NULL WHERE id=?",
                (json.dumps(state, ensure_ascii=False), caption, r["id"]),
            )
    return rid

def restore(journal,hand):
    db=journal.db
    row=db.execute("SELECT id,previous FROM hand_revisions WHERE hand=? AND active=1 ORDER BY id DESC LIMIT 1",(hand,)).fetchone()
    if not row:raise ValueError("Нет предыдущей версии правки.")
    backup=json.loads(row['previous'])
    current=db.execute("SELECT max(id) FROM frames WHERE hand=?",(hand,)).fetchone()[0]
    if current!=backup[-1]['id']:raise ValueError("Сначала отмените шаги, добавленные после правки.")
    with db:
        protect(db,[x['id'] for x in backup])
        for x in backup:db.execute("UPDATE frames SET data=?,caption=?,report=? WHERE id=?",(x['data'],x['caption'],x['report'],x['id']))
        db.execute("UPDATE hand_revisions SET active=0 WHERE id=?",(row['id'],))
    return row['id']
