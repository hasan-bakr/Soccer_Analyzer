from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import json,hashlib,time,threading,math
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
FILES={'field':PROJECT/'tools/homography_annotation/annotations.json','walls':PROJECT/'tools/wall_annotation/wall_sides_cut_firstframe/annotations.json'}
IMAGES=PROJECT/'tools/homography_annotation';LOCK=threading.Lock()
def digest(b):return hashlib.sha256(b).hexdigest()
class Handler(BaseHTTPRequestHandler):
 def reply(self,code,body,ctype='application/json'):
  if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode()
  self.send_response(code);self.send_header('Content-Type',ctype);self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
 def do_GET(self):
  path=self.path.split('?')[0]
  if path=='/api/state':
   with LOCK:
    result={}
    for k,p in FILES.items():
     b=p.read_bytes();result[k]={'data':json.loads(b),'revision':digest(b)}
   return self.reply(200,result)
  if path in ['/cam1.jpg','/cam2.jpg']:return self.reply(200,(IMAGES/path[1:]).read_bytes(),'image/jpeg')
  if path=='/reference.jpg':return self.reply(200,(IMAGES/'reference.jpg').read_bytes(),'image/jpeg')
  if path=='/':return self.reply(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
  self.reply(404,{'error':'Not found'})
 def do_POST(self):
  if self.path!='/api/save':return self.reply(404,{'error':'Not found'})
  try:
   size=int(self.headers.get('Content-Length',0))
   if not 0<size<2000000:raise ValueError('Geçersiz veri boyutu')
   payload=json.loads(self.rfile.read(size));layer=payload['layer'];dest=FILES[layer];data=payload['data']
   if data.get('schema')!='wall_ground_pixels_v1' or set(data['cameras'])!={'cam1','cam2'}:raise ValueError('Geçersiz kayıt şeması')
   for camera in data['cameras'].values():
    ids=[]
    for p in camera['points']:
     if not isinstance(p['id'],str) or not p['id'].strip():raise ValueError('Nokta adı boş')
     if not all(isinstance(p[k],(int,float)) and math.isfinite(p[k]) for k in ['x','y']):raise ValueError('Geçersiz koordinat')
     if not 0<=p['x']<=3840 or not 0<=p['y']<=2160:raise ValueError('Nokta görüntü dışında')
     ids.append(p['id'])
    if len(set(ids))!=len(ids):raise ValueError('Aynı kamerada tekrar eden nokta adı')
    pairs=set()
    for edge in camera.get('connections',[]):
     if not isinstance(edge,list) or len(edge)!=2 or edge[0]==edge[1] or any(k not in ids for k in edge):raise ValueError('Geçersiz çizgi bağlantısı')
     key=tuple(sorted(edge))
     if key in pairs:raise ValueError('Tekrar eden bağlantı')
     pairs.add(key)
   encoded=json.dumps(data,ensure_ascii=False,indent=2).encode()
   with LOCK:
    old=dest.read_bytes()
    if digest(old)!=payload['revision']:return self.reply(409,{'error':'Dosya başka ekranda değişti. Bu sekmede düzenlemeyi durdur; JSON indirerek koru ve sayfayı yenile.'})
    if old!=encoded:
     backup=dest.parent/'history';backup.mkdir(exist_ok=True);(backup/(str(time.time_ns())+'_unified_editor.json')).write_bytes(old)
     temp=dest.with_name('annotations.editor.tmp');temp.write_bytes(encoded);temp.replace(dest)
   return self.reply(200,{'revision':digest(encoded),'saved_to':str(dest)})
  except (ValueError,KeyError,TypeError,json.JSONDecodeError) as e:return self.reply(400,{'error':str(e)})
ThreadingHTTPServer(('127.0.0.1',8772),Handler).serve_forever()
