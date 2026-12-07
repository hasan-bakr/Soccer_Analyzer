from pathlib import Path
import modal,json
ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/bench')
image=(modal.Image.debian_slim(python_version='3.11').apt_install('libgl1','libglib2.0-0').pip_install('torch==2.9.1','torchvision==0.24.1','ultralytics==8.4.209','opencv-python==4.12.0.88','scipy','tensorrt-cu12==10.13.3.9','PyNvVideoCodec==2.2.4').env({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}))
if modal.is_local(): image=image.add_local_dir(ROOT/'outputs/modal_a100_tensorrt_benchmark/inputs','/bench/inputs')
app=modal.App('soccer-nvdec-a100')
@app.function(image=image,gpu='A100',cpu=4,memory=8192,timeout=900)
def run():
 import cv2,torch,PyNvVideoCodec as n,numpy as np,time,resource
 from concurrent.futures import ThreadPoolExecutor
 from ultralytics import YOLO
 from ultralytics.utils import LOGGER
 from torch.nn.functional import interpolate
 import logging
 LOGGER.setLevel(logging.ERROR)
 torch.set_num_threads(2);cv2.setNumThreads(2)
 paths=[f'/bench/inputs/cam{i}.mp4' for i in (1,2)]
 model=YOLO('/bench/inputs/small.engine',task='detect')
 opt=dict(imgsz=[1728,3072],device=0,half=True,conf=.5,verbose=False,end2end=False)
 model.predict(torch.zeros((1,3,1728,3072),device='cuda',dtype=torch.float32),**opt)
 torch.cuda.synchronize()
 results=[]
 for mode in ['cpu','nvdec']*3:
  times={k:0. for k in ['open','read_wait','worker_decode','transfer','resize','inference','collect']}
  t=time.perf_counter()
  if mode=='cpu':
   caps=[cv2.VideoCapture(p) for p in paths];pool=ThreadPoolExecutor(max_workers=2)
   def get(c):
    t=time.perf_counter();ok,x=c.read();return ok,x,time.perf_counter()-t
   pending=[pool.submit(get,c) for c in caps]
  else:
   files=[open(p,'rb') for p in paths]
   caps=[n.CreateSimpleDecoder(f,useDeviceMemory=True,outputColorType=n.OutputColorType.RGBP) for f in files]
  times['open']=time.perf_counter()-t
  start=time.perf_counter();cpu0=time.process_time();boxes=[]
  for i in range(250):
   t=time.perf_counter()
   if mode=='cpu':
    frames=[p.result() for p in pending]
    assert all(a for a,b,c in frames)
    times['worker_decode']+=sum(c for a,b,c in frames)
    images=[b for a,b,c in frames]
    if i<249:pending=[pool.submit(get,c) for c in caps]
   else:
    frames=[c.get_batch_frames(1) for c in caps];assert all(len(f)==1 for f in frames)
    images=[f[0] for f in frames]
   times['read_wait']+=time.perf_counter()-t
   pair=[]
   for im in images:
    t=time.perf_counter()
    x=torch.from_numpy(im).to('cuda').permute(2,0,1).flip(0) if mode=='cpu' else torch.from_dlpack(im)
    torch.cuda.synchronize();times['transfer']+=time.perf_counter()-t
    t=time.perf_counter()
    x=interpolate(x.unsqueeze(0).float(),size=(1728,3072),mode='bilinear',align_corners=False).round_().mul_(1/255).contiguous()
    torch.cuda.synchronize();times['resize']+=time.perf_counter()-t
    t=time.perf_counter();out=model.predict(x,**opt)[0];torch.cuda.synchronize();times['inference']+=time.perf_counter()-t
    t=time.perf_counter();pair.append(out.boxes.data.cpu().numpy().tolist());times['collect']+=time.perf_counter()-t
   boxes.append(pair)
  times['wall']=time.perf_counter()-start;times['process_cpu']=time.process_time()-cpu0
  if mode=='cpu':
   pool.shutdown()
   for c in caps:c.release()
  else:
   del caps
   for f in files:f.close()
  results.append(dict(mode=mode,timing=times,boxes=boxes))
  print(mode,times,flush=True)
 return dict(gpu=torch.cuda.get_device_name(),results=results)
@app.local_entrypoint()
def main():
 report=run.remote()
 out=ROOT/'outputs/modal_a100_nvdec_benchmark'
 out.mkdir(parents=True,exist_ok=True)
 (out/'results.json').write_text(json.dumps(report))
 print('Saved',out/'results.json')

