"""Снимки настоящего Qt на двух масштабах с изолированной учебной SQLite."""
import argparse,json,os,subprocess,sys,tempfile
from pathlib import Path
def run(scale,out):
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QPoint,QRect
    from PIL import Image,ImageDraw
    from poker_coach.ui import MainWindow
    from poker_coach.ui_theme import theme
    from poker_coach import session
    app=QApplication([]);w=MainWindow();results=[]
    with tempfile.TemporaryDirectory() as tmp:
        for W,H in ((1280,720),(1920,1080)):
            sheet=Image.new('RGB',(1260,518),'#152223');dr=ImageDraw.Draw(sheet)
            for mt,mode in enumerate(('light','dark')):
                theme.apply(mode)
                for j,n in enumerate((2,6,9)):
                    tab=w.live_session;tab.store.new_game(n);tab.refresh()
                    t=session.fresh(n);t.update(cards=['As','Kd'],board=['7c','5d','2h'],pot=10,call=0);tab.save(t,'Учебный кадр')
                    w.resize(round(W/scale),round(H/scale));w.show();app.processEvents();pix=w.grab()
                    png=Path(tmp)/'frame.png';pix.save(str(png))
                    with Image.open(png) as im:sheet.paste(im.convert('RGB').resize((420,236)),(420*j,259*mt))
                    dr.text((420*j+5,259*mt+237),f'{W}x{H} / {scale:g} / {mode} / {n} seats',fill='white')
                    rect=QRect(tab.run.mapTo(w,QPoint()),tab.run.size())
                    fit=w.size().width()<=round(W/scale) and w.size().height()<=round(H/scale)
                    results.append(dict(pixels=[W,H],dpr=scale,theme=mode,seats=n,
                        fit=fit,button=w.rect().contains(rect),painted=len(tab.felt.seat_boxes),
                        inside=all(tab.felt.rect().contains(v.toAlignedRect()) for v in tab.felt.seat_boxes.values())))
            sheet.save(out/f'11-{W}-{scale:g}.jpg',quality=78)
    w.close();return results
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--scale',type=float);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.scale:
        rows=run(a.scale,a.out);(a.out/f'11-layout-{a.scale:g}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n');return
    with tempfile.TemporaryDirectory() as tmp:
        for s in ('1','1.5'):
            env={**os.environ,'QT_QPA_PLATFORM':'offscreen','QT_SCALE_FACTOR':s,'XDG_DATA_HOME':tmp,'XDG_CONFIG_HOME':tmp}
            subprocess.run([sys.executable,__file__,'--out',str(a.out),'--scale',s],check=True,env=env)
if __name__=='__main__':main()
