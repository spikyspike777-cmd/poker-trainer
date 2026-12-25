"""Парные оригиналы, уменьшения и синтетические столы. Файлы нигде не сохраняются."""
import argparse,json,random
from pathlib import Path
import numpy as np
from PIL import Image
from PySide6.QtGui import QGuiApplication
from poker_coach import vision
from frame_audit import reading,summarize,complete,obs
from vision_bench import make_table,SEEN_FONTS,UNSEEN_FONTS
def run(manifest,root,n):
    rows=[];rng=random.Random(310)
    for x in json.loads(manifest.read_text())["frames"]:
        with Image.open(root/x["local_image"]) as im:
            for width in (x["width"],960):
                height=round(im.height*width/im.width)
                arr=np.asarray(im.convert("RGB").resize((width,height),Image.Resampling.LANCZOS))
                q=dict(x,width=width,height=height,pred=reading(vision.read(arr),width,height))
                if width!=x["width"]:
                    q.update(origin="transform",id=x["id"]+"-960",root_frame=x["id"],sha256=None,pixel_hash=None,independent=False)
                rows.append(q)
    for i in range(n):
        font=SEEN_FONTS if i%2==0 else UNSEEN_FONTS
        img,h,b,p,style=make_table(rng,font);w,height=img.width(),img.height()
        rows.append(dict(id=f"synthetic-{i:03}",origin="synthetic",source="generated",client="Qt",theme="Qt-study-unseen" if i%2 else "Qt-study-seen",
          split="synthetic",session=None,table=None,hand=None,width=w,height=height,scale=1.,seats=None,rules="synthetic",labels="точно задано генератором",
          verified=True,independent=False,truth=complete(dict(hero=obs(h),board=obs(b) if b else obs(status="absent"),pot=obs(p))),
          pred=reading(vision.read(vision.qimage_to_array(img),ocr=False),w,height)))
    return summarize(rows)
if __name__=="__main__":
    app=QGuiApplication.instance() or QGuiApplication([])
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--manifest",type=Path,required=True);p.add_argument("--inputs",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--synthetic",type=int,default=10)
    a=p.parse_args();a.out.write_text(json.dumps(run(a.manifest,a.inputs,a.synthetic),indent=2,ensure_ascii=False)+"\n")
