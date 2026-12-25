"""Private loopback demo. Fixed local tasks only. No shell or user-provided paths or URLs."""
import argparse
import json
import os
from pathlib import Path
import secrets
import signal
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs

# -I and the Windows embedded distribution omit the directory of the script.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from store import Store,Rejected,dumps
from export import report
from data_jobs import Jobs

ROOT=Path(__file__).resolve().parents[1]
TOKEN=secrets.token_urlsafe(32)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args):
        return

    def send(self,data,code=200,kind='application/json; charset=utf-8',name=None):
        file=hasattr(data,'read')
        if not file and not isinstance(data,bytes): data=dumps(data).encode()
        self.send_response(code)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.send_header('Content-Type',kind)
        if name: self.send_header('Content-Disposition','attachment; filename="'+name+'"')
        self.send_header('Content-Length',str(os.fstat(data.fileno()).st_size if file else len(data)))
        self.end_headers()
        if file:
            while True:
                block=data.read(65536)
                if not block: break
                self.wfile.write(block)
        else:
            self.wfile.write(data)

    def serve(self):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.headers.get('Host')!=host:
            return self.send({'error':'Локальный доступ через 127.0.0.1'},403)
        target=urlsplit(self.path)
        rid=parse_qs(target.query).get('id',[None])[0]
        if self.command=='POST':
            if (self.headers.get('Origin')!='http://'+host or self.headers.get('X-Mag')!=TOKEN or
                self.headers.get_content_type()!='application/json'):
                return self.send({'error':'Обновите страницу для подтверждения сеанса'},403)
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<1024: raise Rejected('Неверный размер запроса')
            if target.path=='/api/datasets':
                try:
                    return self.send(self.server.jobs.start(json.loads(self.rfile.read(length))),202)
                except ValueError:
                    return self.send({'error':'Задание уже запущено, команда не поддерживается или нет полного комплекта.'},409)
            if target.path not in ('/api/start','/api/pause','/api/stop','/api/resume'):
                return self.send({'error':'Нет такой операции'},404)
            return self.send(self.server.store.act(target.path.rsplit('/',1)[1],json.loads(self.rfile.read(length))))
        if target.path=='/api/datasets':return self.send(self.server.jobs.snapshot())
        if target.path=='/api/status':
            return self.send(self.server.store.snapshot(rid))
        if target.path=='/api/export':
            with report(self.server.store,rid) as z:
                return self.send(z,200,'application/zip','MAG_DEMO_'+rid+'.zip')
        if target.path=='/':
            page=(ROOT/'web/index.html').read_text(encoding='utf-8')
            return self.send(page.replace('__TOKEN__',TOKEN).encode(),200,'text/html; charset=utf-8')
        if target.path in ('/app.js','/datasets.js','/style.css'):
            kind='text/javascript' if target.path.endswith('js') else 'text/css'
            return self.send((ROOT/'web'/target.path[1:]).read_bytes(),200,kind+'; charset=utf-8')
        return self.send({'error':'Не найдено'},404)

    def do_GET(self):
        try: self.serve()
        except (BrokenPipeError,ConnectionResetError): pass
        except (Rejected,ValueError) as e:
            self.send({'error':str(e) if isinstance(e,Rejected) else 'Неверный формат'},409)
        except Exception:
            traceback.print_exc()
            self.send({'error':'Ошибка сервера. См. журнал.'},500)
    do_POST=do_GET

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--state',type=Path,default=ROOT/'state')
    parser.add_argument('--watch-stdin',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args()
    os.umask(0o077)
    with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server:
        server.jobs=Jobs()
        try:
            server.store=Store(a.state)
        except BlockingIOError:
            print('BUSY: MAG is already running. Use the first window and its MAG_URL.',flush=True)
            raise SystemExit(3) from None
        url='http://127.0.0.1:'+str(server.server_port)+'/'
        def show():
            try:
                if webbrowser.open(url):return
            except Exception:
                pass
            print('Open this address in your browser: '+url,flush=True)
        def shutdown(*_):
            threading.Thread(target=server.shutdown,daemon=True).start()
        signal.signal(signal.SIGTERM,shutdown)
        signal.signal(signal.SIGINT,shutdown)
        if hasattr(signal,'SIGBREAK'):signal.signal(signal.SIGBREAK,shutdown)
        if a.watch_stdin:
            def watch():
                sys.stdin.buffer.readline()
                shutdown()
            threading.Thread(target=watch,daemon=True).start()
        print('MAG_URL='+url,flush=True)
        if not a.no_browser:
            threading.Timer(.4,show).start()
        try: server.serve_forever(.15)
        finally: server.store.close()
if __name__=='__main__': main()
