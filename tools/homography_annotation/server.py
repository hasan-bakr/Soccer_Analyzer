from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
import json,os,time
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
class Handler(SimpleHTTPRequestHandler):
 def do_POST(self):
  if self.path!='/save':self.send_error(404);return
  try:
   n=int(self.headers.get('Content-Length',0));assert 0<n<2000000
   data=json.loads(self.rfile.read(n));assert data['schema']=='wall_ground_pixels_v1'
   dest=ROOT/'annotations.json'
   if dest.exists():
    backup=ROOT/'history';backup.mkdir(exist_ok=True);(backup/(str(time.time_ns())+'.json')).write_bytes(dest.read_bytes())
   tmp=ROOT/'annotations.tmp';tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(dest)
   self.send_response(200);self.end_headers();self.wfile.write(b'OK')
  except Exception as e:self.send_error(400,str(e))
ThreadingHTTPServer(('127.0.0.1',8771),Handler).serve_forever()
