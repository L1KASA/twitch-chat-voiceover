# -*- coding: utf-8 -*-
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
for key, value in {
    'HF_HOME': ROOT / 'cache' / 'huggingface',
    'TORCH_HOME': ROOT / 'cache' / 'torch',
    'RUACCENT_CACHE': ROOT / 'cache' / 'ruaccent',
    'OMP_NUM_THREADS': '2',
    'MKL_NUM_THREADS': '2',
}.items():
    os.environ.setdefault(key, str(value))
import json, queue, random, re, socket, ssl, threading, time, traceback
import tkinter as tk
from tkinter import ttk

from antiflood import RateLimiter
from moderation import is_blocked, load_stems
from stress import load_accentizer, synthesize_chunks
from textproc import sanitize_text, strip_ctcp_action

MODEL = ROOT/'models'/'yennefer'/'TW3_F_Yennefer_Rus (G_500).pth'
CONFIG = ROOT/'models'/'yennefer'/'TW3_F_Yennefer_Rus (config).json'
PIPER = ROOT/'models'/'ru_RU-irina-medium.onnx'
SETTINGS = ROOT/'tts_settings.json'
BANNED_STEMS = ROOT/'banned_stems.txt'
PROFANITY_STEMS = ROOT/'profanity_stems.txt'
PROFANITY_FILTER = False
TEST = 'Привет, ведьмак. Неужели ты опять ввязался в неприятности?'
MAX_QUEUE = 8
MAX_AUDIO_SECONDS = 20.0
MAX_LOG_LINES = 300
USER_COOLDOWN = 3.0
GLOBAL_INTERVAL = 0.75
DEDUPE_WINDOW = 15.0

class App:
    def __init__(self, root):
        self.root = root
        root.title('Witcher Twitch TTS — CUDA')
        root.geometry('700x480')
        self.jobs = queue.Queue(MAX_QUEUE)
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.generation = 0
        self.chat_stop = None
        self.chat_socket = None
        self.audio_lock = threading.Lock()
        self.ready = False
        self.closing = False
        self.stems = set(load_stems(BANNED_STEMS))
        if PROFANITY_FILTER:
            self.stems |= set(load_stems(PROFANITY_STEMS))
        self.limiter = RateLimiter(
            user_cooldown=USER_COOLDOWN, global_interval=GLOBAL_INTERVAL,
            global_burst=3.0, dedupe_window=DEDUPE_WINDOW,
        )
        self.last_flood_log = 0.0
        try:
            saved = json.loads(SETTINGS.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            saved = {}
        self.channel = tk.StringVar(value=saved.get('channel', ''))
        self.volume = tk.DoubleVar(value=saved.get('volume', 0.8))
        self.test = tk.StringVar(value=TEST)
        self.status = tk.StringVar(value='Загрузка моделей CUDA…')
        frame = ttk.Frame(root, padding=12); frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Йеннифэр • RTX 3060 / CUDA', font=('Segoe UI', 14, 'bold')).pack(anchor='w')
        status_row = ttk.Frame(frame); status_row.pack(fill='x', pady=(3, 10))
        ttk.Label(status_row, textvariable=self.status).pack(side='left')
        self.retry_button = ttk.Button(status_row, text='Повторить загрузку', command=self.retry_load, state='disabled')
        self.retry_button.pack(side='right')
        row=ttk.Frame(frame); row.pack(fill='x')
        ttk.Label(row,text='Канал Twitch:').pack(side='left')
        ttk.Entry(row,textvariable=self.channel).pack(side='left',fill='x',expand=True,padx=6)
        self.start_button=ttk.Button(row,text='Подключить',command=self.start_chat,state='disabled'); self.start_button.pack(side='left')
        ttk.Button(row,text='Отключить',command=self.disconnect).pack(side='left',padx=4)
        row=ttk.Frame(frame); row.pack(fill='x',pady=8)
        ttk.Entry(row,textvariable=self.test).pack(side='left',fill='x',expand=True)
        self.test_button=ttk.Button(row,text='Тест',command=lambda:self.enqueue(self.test.get(), 'Тест'),state='disabled'); self.test_button.pack(side='left',padx=4)
        row=ttk.Frame(frame); row.pack(fill='x')
        ttk.Label(row,text='Громкость').pack(side='left')
        self.volume_scale = ttk.Scale(row,from_=0,to=1,variable=self.volume)
        self.volume_scale.pack(side='left',fill='x',expand=True,padx=8)
        self.volume_scale.bind('<ButtonRelease-1>', lambda e: self.save())
        ttk.Button(row,text='Стоп / очистить очередь',command=self.clear).pack(side='left')
        ttk.Label(frame,text='Звук: устройство Windows по умолчанию. Ссылки, команды ! и запрещённые слова пропускаются.').pack(anchor='w',pady=8)
        self.log=tk.Text(frame,height=12,wrap='word',state='disabled'); self.log.pack(fill='both',expand=True)
        if not self.stems:
            self.write('Предупреждение: banned_stems.txt пуст или не найден — фильтр запрещённых слов не активен.')
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(100,self.poll)
        threading.Thread(target=self.worker,daemon=True).start()

    def write(self,text):
        try:
            self.log.configure(state='normal')
            self.log.insert('end',str(text)+'\n')
            lines=int(self.log.index('end-1c').split('.')[0])
            if lines>MAX_LOG_LINES:
                self.log.delete('1.0', f'{lines-MAX_LOG_LINES+1}.0')
            self.log.see('end')
            self.log.configure(state='disabled')
        except tk.TclError:
            pass
    def poll(self):
        if self.closing: return
        try:
            while True:
                try: kind, payload = self.events.get_nowait()
                except queue.Empty: break
                try:
                    if kind=='ready':
                        self.ready=True; self.status.set(payload)
                        self.start_button.configure(state='normal'); self.test_button.configure(state='normal')
                        self.retry_button.configure(state='disabled')
                    elif kind=='fatal':
                        self.status.set('Ошибка загрузки'); self.retry_button.configure(state='normal'); self.write(payload)
                    elif kind=='chat':
                        token,user,text=payload
                        if token is self.chat_stop and not token.is_set(): self.enqueue(text,user)
                    elif kind=='net':
                        token,message=payload
                        if token is self.chat_stop: self.write(message)
                    else: self.write(payload)
                except Exception:
                    self.write(traceback.format_exc())
        finally:
            if not self.closing:
                try: self.root.after(100,self.poll)
                except tk.TclError: pass
    def enqueue(self,text,user):
        if not self.ready: return
        raw=str(text)
        if raw.lstrip().startswith(('!', '/')):
            return
        if is_blocked(raw, self.stems):
            self.write(f'{user}: [скрыто модерацией]')
            return
        clean=sanitize_text(raw)
        if not clean: return
        if is_blocked(clean, self.stems):
            self.write(f'{user}: [скрыто модерацией]')
            return
        now=time.monotonic()
        if user != 'Тест' and not self.limiter.allow(user, clean, now=now):
            if now-self.last_flood_log>5.0:
                self.last_flood_log=now
                self.write('Слишком много сообщений — часть пропущена.')
            return
        try:
            self.jobs.put_nowait((self.generation,clean,user,float(self.volume.get())))
            self.write(f'{user}: {clean}')
        except queue.Full:
            self.write('Очередь заполнена — сообщение пропущено.')
    def clear(self):
        with self.audio_lock:
            self.generation+=1
            while True:
                try: self.jobs.get_nowait()
                except queue.Empty: break
            if hasattr(self,'sd'):
                try: self.sd.stop()
                except Exception: pass
        self.write('Очередь очищена. Текущая генерация не будет воспроизведена.')
    def retry_load(self):
        if self.closing or self.ready: return
        self.retry_button.configure(state='disabled')
        self.status.set('Загрузка моделей CUDA…')
        threading.Thread(target=self.worker,daemon=True).start()
    def worker(self):
        try:
            import numpy as np
            import torch, librosa, sounddevice as sd, soundfile as sf
            from piper import PiperVoice
            from so_vits_svc_fork.inference.core import Svc
            self.sd=sd
            torch.set_num_threads(2)
            if not torch.cuda.is_available(): raise RuntimeError('CUDA недоступна. CPU fallback отключён.')
            for f in (MODEL,CONFIG,PIPER,Path(str(PIPER)+'.json')):
                if not f.is_file(): raise FileNotFoundError(f)
            speaker=next(iter(json.loads(CONFIG.read_text(encoding='utf-8-sig'))['spk']))
            piper=PiperVoice.load(PIPER,use_cuda=False)
            svc=Svc(net_g_path=MODEL.as_posix(),config_path=CONFIG.as_posix(),device='cuda:0')
            (ROOT/'output').mkdir(exist_ok=True)
            accentizer=load_accentizer(threads=2)
            status=f'Готово: {torch.cuda.get_device_name(0)}'
            if accentizer is None:
                status+=' (ударения: fallback)'
            self.events.put(('ready',status))
            if accentizer is None:
                self.events.put(('log','ruaccent недоступен — ударения расставляет espeak.'))
        except Exception:
            self.events.put(('fatal',traceback.format_exc())); return
        while not self.stop.is_set():
            try: generation,text,user,volume=self.jobs.get(timeout=.25)
            except queue.Empty: continue
            try:
                if generation!=self.generation: continue
                t=time.perf_counter()
                chunks=list(synthesize_chunks(piper,text,accentizer,max_seconds=MAX_AUDIO_SECONDS))
                if not chunks: continue
                audio=np.concatenate([a for _,a in chunks]).astype(np.float32)
                audio=librosa.resample(audio,orig_sr=chunks[0][0],target_sr=svc.target_sample)
                with torch.no_grad():
                    result=svc.infer_silence(audio.astype(np.float32),speaker=speaker,auto_predict_f0=True,f0_method='dio',db_thresh=-20,max_chunk_seconds=MAX_AUDIO_SECONDS)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-t
                result=np.clip(np.nan_to_num(result),-1,1).astype(np.float32)
                if not len(result): continue
                volume=min(1.0,max(0.0,float(volume)))
                with self.audio_lock:
                    if generation!=self.generation or self.stop.is_set(): continue
                    sf.write(str(ROOT/'output'/'last_yennefer.wav'),result,svc.target_sample)
                    sd.play(np.clip(result*volume,-1,1),svc.target_sample)
                self.events.put(('log',f'Генерация: {elapsed:.2f} с | звук: {len(result)/svc.target_sample:.1f} с'))
                sd.wait()
            except Exception:
                self.events.put(('log',traceback.format_exc()))
    def start_chat(self):
        channel=self.channel.get().strip().lower().removeprefix('#').rstrip('/').split('/')[-1]
        if not re.fullmatch(r'[a-z0-9_]{1,25}',channel): self.write('Введи логин Twitch-канала.'); return
        self.disconnect(); self.channel.set(channel)
        token=threading.Event(); self.chat_stop=token
        self.save()
        threading.Thread(target=self.chat_loop,args=(channel,token),daemon=True).start()
    def disconnect(self):
        if self.chat_stop: self.chat_stop.set()
        self.chat_stop=None
        # Socket has a short timeout; the worker exits without blocking the GUI.
    def chat_loop(self,channel,token):
        seen={}
        backoff=5.0
        while not token.is_set():
            try:
                with socket.create_connection(('irc.chat.twitch.tv',6697),timeout=10) as raw:
                    with ssl.create_default_context().wrap_socket(raw,server_hostname='irc.chat.twitch.tv') as conn:
                        conn.settimeout(1)
                        nick=f'justinfan{random.randint(100000,999999)}'
                        def send(line): conn.sendall((line+'\r\n').encode('utf-8'))
                        send('PASS SCHMOOPIIE'); send('NICK '+nick); send('JOIN #'+channel)
                        self.events.put(('net',(token,'Подключение IRC: #'+channel)))
                        backoff=5.0
                        buf=b''
                        while not token.is_set():
                            try: data=conn.recv(8192)
                            except socket.timeout: continue
                            if not data: raise ConnectionError('Соединение закрыто')
                            buf+=data
                            if len(buf)>65536: raise ConnectionError('IRC буфер переполнен')
                            while b'\n' in buf:
                                rawline,buf=buf.split(b'\n',1)
                                line=rawline.decode('utf-8',errors='replace').rstrip('\r')
                                if line.startswith('PING '): send('PONG '+line[5:]); continue
                                if ' NOTICE ' in line: self.events.put(('net',(token,line)))
                                if ' 001 ' in line: self.events.put(('net',(token,'IRC авторизация принята.')))
                                if ' RECONNECT' in line: raise ConnectionError('Twitch запросил переподключение')
                                match=re.match(r'(?:@[^ ]+ )?:([^! ]+)!\S+ PRIVMSG #([^ ]+) :(.*)',line)
                                if not match: continue
                                user,ch,text=match.groups()
                                if ch.lower()!=channel or user.lower() in {'nightbot','streamelements','streamlabs','moobot','fossabot'}: continue
                                text=strip_ctcp_action(text)
                                if not text.strip(): continue
                                now=time.monotonic()
                                if now-seen.get(user,-1000)<5: continue
                                seen[user]=now
                                if len(seen)>1000: seen={k:v for k,v in seen.items() if now-v<60}
                                self.events.put(('chat',(token,user,text)))
            except Exception as exc:
                if not token.is_set(): self.events.put(('net',(token,f'IRC: {exc}. Повтор через {int(backoff)} секунд.')))
                token.wait(backoff)
                backoff=min(backoff*2,60.0)
    def save(self):
        try: SETTINGS.write_text(json.dumps({'channel':self.channel.get(),'volume':self.volume.get()},ensure_ascii=False,indent=2),encoding='utf-8')
        except OSError as exc: self.write(exc)
    def close(self):
        self.save(); self.disconnect(); self.stop.set(); self.clear(); self.closing=True; self.root.destroy()

if __name__=='__main__':
    root=tk.Tk(); App(root); root.mainloop()
