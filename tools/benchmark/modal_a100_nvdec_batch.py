from pathlib import Path
import modal,json
ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/bench')
image=(modal.Image.debian_slim(python_version='3.11').apt_install('libgl1','libglib2.0-0').pip_install('torch==2.9.1','torchvision==0.24.1','ultralytics==8.4.209','opencv-python==4.12.0.88','scipy','tensorrt-cu12==10.13.3.9','PyNvVideoCodec==2.2.4','onnx==1.19.1','onnxslim').env({'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}))
if modal.is_local(): image=image.add_local_dir(ROOT/'outputs/modal_a100_tensorrt_benchmark/inputs','/bench/inputs')
app=modal.App('soccer-nvdec-batch-a100')
@app.function(image=image,gpu='A100',cpu=4,memory=16384,timeout=2400)
def run():
 import torch,PyNvVideoCodec as n,numpy as np,time,shutil,tempfile
 from ultralytics import YOLO
 from ultralytics.utils import LOGGER
 from torch.nn.functional import interpolate
 import logging
 LOGGER.setLevel(logging.ERROR)
 torch.set_num_threads(2)
 tmp=Path(tempfile.mkdtemp());shutil.copy2('/bench/inputs/small.pt',tmp/'small.pt')
 t=time.perf_counter()
 print('Dinamik batch 1-8 TensorRT motoru üretiliyor',flush=True)
 path=YOLO(str(tmp/'small.pt')).export(format='engine',imgsz=[1728,3072],batch=8,half=True,dynamic=True,workspace=4,device=0,simplify=True,nms=False,end2end=False)
 export=time.perf_counter()-t
 model=YOLO(str(path),task='detect')
 opt=dict(imgsz=[1728,3072],device=0,half=True,conf=.5,verbose=False,end2end=False)
 results=[]
 for size in [1,2,4,8]*3:
  model.predict(torch.zeros((size,3,1728,3072),device='cuda'),**opt)
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  files=[open(f'/bench/inputs/cam{i}.mp4','rb') for i in (1,2)]
  dec=[n.CreateSimpleDecoder(f,useDeviceMemory=True,outputColorType=n.OutputColorType.RGBP) for f in files]
  times={'decode':0.,'prepare':0.,'infer':0.,'collect':0.}
  start=time.perf_counter();cpu=time.process_time();boxes=[]
  pending=[]
  def predict(batch):
   t=time.perf_counter()
   x=torch.cat(batch)
   torch.cuda.synchronize();times['prepare']+=time.perf_counter()-t
   t=time.perf_counter()
   out=model.predict(x,**opt)
   torch.cuda.synchronize();times['infer']+=time.perf_counter()-t
   t=time.perf_counter()
   for r in out:boxes.append(r.boxes.data.cpu().numpy().tolist())
   times['collect']+=time.perf_counter()-t
  for frame in range(250):
   t=time.perf_counter();images=[d.get_batch_frames(1)[0] for d in dec];times['decode']+=time.perf_counter()-t
   for im in images:
    t=time.perf_counter()
    x=torch.from_dlpack(im)
    x=interpolate(x.unsqueeze(0).float(),size=(1728,3072),mode='bilinear',align_corners=False).round_().mul_(1/255).contiguous()
    torch.cuda.synchronize();times['prepare']+=time.perf_counter()-t
    pending.append(x)
    if len(pending)==size:
     predict(pending);pending=[]
  if pending: predict(pending)
  times['wall']=time.perf_counter()-start;times['cpu']=time.process_time()-cpu
  results.append(dict(batch=size,times=times,peak_torch_mib=torch.cuda.max_memory_allocated()/2**20,boxes=boxes))
  print('batch',size,times,flush=True)
  del dec
  for f in files:f.close()
 return dict(gpu=torch.cuda.get_device_name(),export_s=export,results=results)
@app.local_entrypoint()
def main():
 d=run.remote();out=ROOT/'outputs/modal_a100_nvdec_batch';out.mkdir(parents=True,exist_ok=True)
 (out/'results.json').write_text(json.dumps(d));print('Saved',out)

