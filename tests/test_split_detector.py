import sys
from pathlib import Path
import unittest
import numpy as np
from ultralytics.engine.results import Results
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from soccer_analyzer.perception.split_detector import SplitYoloDetector

class FakeModel:
    def __init__(self,names,boxes):self.names=names;self.boxes=boxes;self.calls=[]
    def predict(self,frames,**kwargs):
        self.calls.append(kwargs)
        return [Results(orig_img=f,path='',names=self.names,boxes=np.array(self.boxes,dtype=np.float32).reshape(-1,6)) for f in frames]
    def to(self,device):return self

class SplitDetectorTests(unittest.TestCase):
    def test_discards_old_ball_preserves_players_and_remaps_highest_ball(self):
        frame=np.zeros((64,64,3),np.uint8)
        player=FakeModel({5:'ball',1:'player',2:'goalkeeper'},[[1,2,3,4,.99,5],[4,5,14,25,.9,1],[30,1,50,20,.8,2]])
        ball=FakeModel({7:'ball'},[[10,11,12,13,.6,7],[20,21,23,24,.8,7]])
        model=SplitYoloDetector(player,'unused.pt',ball_model=ball)
        result=model.predict([frame,frame],imgsz=2176,conf=.1)
        self.assertEqual(len(result),2)
        np.testing.assert_allclose(result[0].boxes.data[:2,:4].numpy(),[[4,5,14,25],[30,1,50,20]])
        np.testing.assert_allclose(result[0].boxes.data[2,:4].numpy(),[20,21,23,24])
        self.assertEqual(result[0].boxes.cls.tolist(),[1,2,5])
        self.assertEqual(len(player.calls),1);self.assertEqual(len(ball.calls),2)
        self.assertEqual(player.calls[0]['imgsz'],2176);self.assertEqual(ball.calls[0]['imgsz'],3072)
        self.assertEqual(ball.calls[0]['conf'],.4)
    def test_ball_miss_does_not_restore_old_model_ball(self):
        frame=np.zeros((64,64,3),np.uint8)
        player=FakeModel({0:'ball',1:'player'},[[1,1,5,5,.99,0]])
        ball=FakeModel({0:'ball'},[[2,2,5,5,.39,0]])
        model=SplitYoloDetector(player,'unused.pt',ball_model=ball)
        self.assertEqual(len(model.predict([frame])[0].boxes),0)
        self.assertEqual(model.predict([]),[])
    def test_rejects_wrong_checkpoint_class_metadata(self):
        with self.assertRaises(ValueError):
            SplitYoloDetector(FakeModel({0:'ball'},[]),'unused.pt',ball_model=FakeModel({0:'player'},[]))

if __name__=='__main__':unittest.main()
