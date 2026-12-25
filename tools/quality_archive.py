"""Сохранить неизменённые измерения, пересчитав сводки и интервалы по сырым позициям."""
import argparse
import gzip
import json
from pathlib import Path
from quality_report import group

def archive(source,target):
    r=json.loads(source.read_text())
    rows=r["rows"];r["groups"]={"all":group(rows)}
    for k in ("street","node","range_source","spr","texture","preflop"):
        for v in sorted({s[k] for s in rows}):r["groups"][f"{k}={v}"]=group([s for s in rows if s[k]==v])
    r["warning"]="½ NashConv относится только к дереву игры; ошибка EV относительно независимого движка не измеряет качество реальных данных."
    # Source files that produced the native/ref models and case rows have the same tree
    # at these revisions; only documentation, smoke selection and summaries changed.
    r["provenance_note"]="Ветки дерева и числовые наблюдения получены реализацией шага 03. Сводки и интервалы пересчитаны без повторного solve. Замеры времени выполнены параллельно с другими тестами на общем Linux-хосте."
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("wb") as stream,gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as out:
        out.write((json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode())
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("target",type=Path)
    a=p.parse_args();archive(a.source,a.target)
