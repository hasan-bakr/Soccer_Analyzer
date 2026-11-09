import json
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/ball_tracking'))
from replay_resources import ReplayBudget,write_json,write_jsonl


def test_stream_handles_numpy_nonfinite_and_records(tmp_path):
    p=tmp_path/'data.json';write_json(p,dict(array=np.array([[1,np.nan],[np.inf,2]]),scalar=np.int64(3)))
    assert json.loads(p.read_text())==dict(array=[[1,None],[None,2]],scalar=3)
    q=tmp_path/'data.jsonl';write_jsonl(q,[{'x':np.float32(1)},{'x':2}])
    assert [json.loads(l) for l in q.read_text().splitlines()]==[{'x':1},{'x':2}]


def test_failed_serialization_preserves_previous_file(tmp_path):
    p=tmp_path/'data.json';p.write_text('{"old":true}')
    with pytest.raises(TypeError):write_json(p,{'bad':object()})
    assert json.loads(p.read_text())=={'old':True}
    assert not list(tmp_path.glob('*.partial'))


def test_second_replay_rejected_and_memory_limit_restored(tmp_path,monkeypatch):
    import resource
    before=resource.getrlimit(resource.RLIMIT_AS)
    # Lock/restore semantics must not depend on RAM or torch loaded by other tests.
    import os,replay_resources
    current=int(Path('/proc/self/statm').read_text().split()[0])*os.sysconf('SC_PAGE_SIZE')
    limit=current+2**30
    monkeypatch.setattr(replay_resources,'available_memory_bytes',lambda:limit)
    a=ReplayBudget(limit/2**30,0,tmp_path/'lock').acquire()
    try:
        with pytest.raises(RuntimeError,match='Another local'):ReplayBudget(100,0,tmp_path/'lock').acquire()
    finally:a.close()
    assert resource.getrlimit(resource.RLIMIT_AS)==before


def test_native_hypothesis_stream_preserves_tracking_output(tmp_path):
    from soccer_analyzer.tracking.ball_imm_offline import OfflineBallIMM,OfflineConfig
    def project(cam,x):return 20*np.asarray(x[:2])
    frames=[dict(timestamp_s=k*.04,observations=[dict(camera_id='a',pixel_xy=[20+k*.8,40])]) for k in range(4)]
    results=[]
    for native in (False,True):
        e=OfflineBallIMM(project,OfflineConfig(beam_width=3,serialize_hypotheses=not native))
        result=e.run(frames,[1,2,0,1,0,0],np.eye(6)*.01)
        q=tmp_path/f'{native}.json';write_json(q,result);results.append(json.loads(q.read_text()))
    assert results[0]==results[1]
