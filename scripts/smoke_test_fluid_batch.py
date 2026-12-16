"""Test batch checkpointing with an intentional stream failure; uses synthetic frames."""
import asyncio,json,socket,subprocess,sys,tempfile
from pathlib import Path
import cv2,numpy as np,uvicorn
from fastapi import FastAPI
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from web.metadata_stream import install_metadata_routes
from web.recordings import install_recording_routes
from src.frame_reader import FrameReader
class Engine:
 size_hw=(384,640);runtime_label='NPU (synthetic integration test)'
 calls=0
 def make_conflict_predictor(self):return None
 def detect(self,x):
  self.calls+=1
  if self.calls==4:raise RuntimeError('Intentional disconnect to exercise resume')
  return [np.zeros((1,1,6),dtype=np.float32)]
async def main():
 with tempfile.TemporaryDirectory(dir=ROOT/'outputs',prefix='batch-check-') as td:
  d=Path(td);sources=[]
  for name in ('a','b'):
   v=d/f'{name}.mp4';w=cv2.VideoWriter(str(v),cv2.VideoWriter_fourcc(*'mp4v'),10,(640,384));assert w.isOpened()
   for i in range(6):w.write(np.full((384,640,3),i*20,np.uint8))
   w.release();sources.append(v)
  packets=list(FrameReader(sources[0],start_frame=3));assert [p.frame_id for p in packets]==[3,4,5]
  full=list(FrameReader(sources[0]));np.testing.assert_array_equal(packets[0].image_rgb,full[3].image_rgb)
  app=FastAPI();state={'engine':Engine(),'recordings_dir':d};install_metadata_routes(app,state);install_recording_routes(app,state,ROOT)
  sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
  server=uvicorn.Server(uvicorn.Config(app,log_level='error'));task=asyncio.create_task(server.serve(sockets=[sock]))
  for _ in range(500):
   if server.started:break
   await asyncio.sleep(.01)
  manifest=d/'batch_test.json'
  m={'videos':[{'source':str(v),'local_path':str(v),'recording':v.stem+'.jsonl','expected_frames':6,'status':'queued','frames_saved':0} for v in sources], 'recordings_dir':str(d),'url':f'ws://127.0.0.1:{port}/ws/infer','conflict_mode':'ttc','encoding':'lossless','total_frames':12,'retry_delay_s':1}
  manifest.write_text(json.dumps(m))
  proc=await asyncio.create_subprocess_exec(sys.executable,'scripts/run_fluid_batch.py','--manifest',str(manifest),stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
  try:
   output,_=await asyncio.wait_for(proc.communicate(),40);print(output.decode());assert proc.returncode==0
   m=json.loads(manifest.read_text());assert m['status']=='done' and m['frames_saved']==12 and m['completed_videos']==2
   for i,v in enumerate(m['videos']):
    rows=[json.loads(l) for l in (d/v['recording']).open()];assert [r['frame_id'] for r in rows]==list(range(6)) and [r['record_index'] for r in rows]==list(range(6))
    if i==0:assert [r['track_epoch'] for r in rows]==[0,0,0,1,1,1]
    assert (d/v['recording']).with_suffix('.summary.json').exists()
   import urllib.request
   def read_jobs():
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/recordings') as response:return json.load(response)['jobs']
   jobs=await asyncio.to_thread(read_jobs);assert jobs[0]['batch'] and jobs[0]['status']=='done'
   print('[OK] Frame seek matches original; failed connection resumes without missing/duplicate frames; tracker epoch changes; two-video queue completes and web reads status')
  finally:
   if proc.returncode is None:proc.terminate();await proc.wait()
   server.should_exit=True;await task;sock.close()
asyncio.run(main())
