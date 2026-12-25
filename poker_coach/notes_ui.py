"""Только после просмотра: разбор заметки локально или отдельная передача текста."""
import hashlib,json,time
from urllib.parse import urlsplit
from PySide6.QtCore import QSettings,Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QPushButton,QMessageBox
from .opponent_notes import facts

def receipt(settings,url,player,text):
    key=hashlib.sha256((player+'\n'+text).encode()).hexdigest()
    old=json.loads(settings.value('transfers','[]'));old.append(dict(time=int(time.time()),host=urlsplit(url).netloc,sha256=key))
    settings.setValue('transfers',json.dumps(old[-200:]));settings.sync()

class NotesDialog(QDialog):
    def __init__(self,parent,text,player,settings=None):
        super().__init__(parent);self.setWindowTitle('Проверить наблюдения');self.text=text;self.player=player;self.settings=settings or QSettings('PokerCoach','NoteTransfers')
        self.rows,self.issues=facts(text,player);v=QVBoxLayout(self);self.view=QLabel();self.view.setTextFormat(Qt.TextFormat.PlainText);self.view.setWordWrap(True);v.addWidget(self.view)
        self.remote=QPushButton('Проверить внешней моделью…');self.remote.clicked.connect(self.send);v.addWidget(self.remote)
        self.apply=QPushButton('Применить перечисленные факты');self.apply.clicked.connect(self.accept);v.addWidget(self.apply)
        b=QPushButton('Оставить исходное решение');b.clicked.connect(self.reject);v.addWidget(b);self.resize(540,320);self.update_view()
    def update_view(self):
        lines=[f'Игрок: {self.player}. Проверьте каждую цифру:']+[f'{f.stat} {f.percent:g}% · '+(f'выборка {f.sample} рук' if f.sample else 'выборка неизвестна')+f' · «{f.quote}»' for f in self.rows]+self.issues
        self.view.setText('\n'.join(lines));self.apply.setEnabled(bool(self.rows))
    def send(self):
        from . import vision_remote
        try:url=vision_remote.endpoint()
        except ValueError:
            self.issues=['Сервис не настроен. Локальный разбор по-прежнему доступен.'];self.update_view();return
        host=urlsplit(url).netloc
        confirm=QMessageBox(QMessageBox.Icon.Question,'Передача текста',f'Отправить на {host} только роль/имя «{self.player}» и следующий точный текст? Карты, банк, история и отчёт не прикладываются.\n\n{self.text}',QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,self)
        confirm.setTextFormat(Qt.TextFormat.PlainText);confirm.setDefaultButton(QMessageBox.StandardButton.No)
        if confirm.exec()!=QMessageBox.StandardButton.Yes:return
        receipt(self.settings,url,self.player,self.text)
        from threading import Thread
        from queue import SimpleQueue,Empty
        from PySide6.QtCore import QTimer
        text,player=self.text,self.player;replies=SimpleQueue()
        def fetch():
            try:replies.put(vision_remote.inspect_notes(text,player))
            except Exception:replies.put(None)
        self.remote.setEnabled(False);self.issues=['Запрос отправлен. Можно закрыть окно, не применяя изменения.'];self.update_view()
        timer=QTimer(self);timer.setInterval(40);self.finished.connect(lambda _:timer.stop())
        def poll():
            try:response=replies.get_nowait()
            except Empty:return
            timer.stop()
            if isinstance(response,list):
                self.rows=response;self.issues=['Получены только подтверждённые цитатами значения. Примените их отдельной кнопкой.']
            else:self.issues=['Сервис недоступен или ответ недопустим. Сохранён локальный разбор.']
            self.remote.setEnabled(True);self.update_view()
        timer.timeout.connect(poll);timer.start()
        # Сеть работает вне Qt; уничтожение окна не уничтожает выполняющийся QThread
        # и не удерживает выход приложения. Уже переданный запрос нельзя отозвать.
        Thread(target=fetch,name='note-check',daemon=True).start()

def choose(parent,text,player):
    if not text.strip():return []
    d=NotesDialog(parent,text,player);return d.rows if d.exec()==QDialog.DialogCode.Accepted else []
