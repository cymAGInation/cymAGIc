"""Known transformations, learner evaluation order, archive and live wrapper.

    python3 harness/relational_motion_test.py
"""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relational_motion import (METRICS, Background, RelationalObserver, ResponseLearner,
                               SessionArchive, action_context, relationships, texture_image, track_pair)
from relational_resnet import scan, split_groups


class RelationalTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(19)
        self.points = self.rng.uniform(20, 100, (40, 2))
        self.image = cv2.GaussianBlur(self.rng.integers(0, 255, (128, 128), np.uint8), (0, 0), 1.3)

    def test_translation_has_travel_without_internal_deformation(self):
        s = relationships(self.points, self.points + [3, 2])
        self.assertGreater(s['travel'], .1)
        self.assertLess(s['relative_motion'], 1e-10)
        self.assertLess(s['stretch'], 1e-10)
        self.assertAlmostEqual(s['neighbor_retention'], 1)

    def test_rotation_and_stretch_are_distinct(self):
        angle = .17
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        s = relationships(self.points, self.points @ rotation.T)
        self.assertAlmostEqual(s['turn'], angle)
        self.assertLess(s['stretch'], 1e-10)
        self.assertGreater(s['relative_motion'], .1)
        s = relationships(self.points, self.points * 1.08)
        self.assertAlmostEqual(s['stretch'], .08)

    def test_units_independent_of_camera_scale(self):
        a = self.points
        b = a + self.rng.normal(0, 2, a.shape)
        x, y = relationships(a, b), relationships(3*a, 3*b)
        for k in METRICS:
            self.assertAlmostEqual(x[k], y[k], places=10)

    def test_polarity_and_brightness_do_not_invent_motion(self):
        a, mask, _ = texture_image(self.image)
        b, _, _ = texture_image(255-self.image)
        result, error = track_pair(a, b, mask)
        self.assertIsNone(error)
        self.assertLess(result['relative_motion'], .005)
        self.assertLess(result['travel'], .005)
        b, _, _ = texture_image(self.image.astype(float)*.6+30)
        result, error = track_pair(a, b, mask)
        self.assertIsNone(error)
        self.assertLess(result['relative_motion'], .01)

    def test_real_image_tracking_translation(self):
        a, mask, _ = texture_image(self.image)
        shifted = cv2.warpAffine(self.image, np.float32([[1,0,1.5],[0,1,0]]), (128,128), borderMode=cv2.BORDER_REFLECT)
        b, _, _ = texture_image(shifted)
        result, error = track_pair(a, b, mask)
        self.assertIsNone(error)
        self.assertGreater(result['travel'], .08)
        self.assertLess(result['relative_motion'], .025)

    def test_flat_gap_and_new_view_are_not_zero_motion(self):
        observer = RelationalObserver()
        observer.update(np.full((128,128),128,np.uint8),45,.2,0,view=(1,2,3))
        s = observer.update(np.full((128,128),128,np.uint8),45,.2,.2,view=(1,2,3))
        self.assertFalse(s['valid'])
        self.assertNotIn('relative_motion',s)
        observer.update(self.image,45,.2,.4,view=(1,2,3))
        observer.update(self.image,45,.2,.6,view=(1,2,3))
        s = observer.update(self.image,45,.2,3,view=(1,2,3))
        self.assertFalse(s['valid'])
        s = observer.update(self.image,45,.2,3.2,view=(1,2,4))
        self.assertFalse(s['valid'])

    def test_predictor_scores_before_learning(self):
        learner = ResponseLearner()
        previous = np.zeros(6)
        target = np.ones(6)*.2
        context = action_context(45,.1,45,.2,.2)
        prediction = learner.observe(previous, context, target)
        np.testing.assert_array_equal(prediction, previous)
        self.assertAlmostEqual(learner.error, .04)
        for _ in range(200):
            learner.observe(previous,context,target)
        self.assertGreater(learner.summary()['prequential_skill'], .95)

    def test_bounded_archive_records_only_prior_image_windows(self):
        with tempfile.TemporaryDirectory() as folder:
            archive=SessionArchive(folder,max_bytes=300000)
            frames=np.zeros((4,128,128),np.uint8)
            for i in range(8):
                archive.add(frames,np.zeros(6),np.zeros(6),np.ones(6),float(i),1)
            archive.checkpoint(ResponseLearner())
            self.assertIsNotNone(archive.disabled)
            files=list(Path(folder).rglob('*.npz'))
            self.assertTrue(files)
            count=0
            for f in files:
                with np.load(f,allow_pickle=False) as d:
                    count+=len(d['target'])
                    self.assertEqual(d['frames'].shape[1:],(4,128,128))
            self.assertLessEqual(count,4)

    def test_observer_records_and_background_closes(self):
        with tempfile.TemporaryDirectory() as folder:
            observer=RelationalObserver(folder)
            for i in range(25):
                frame=cv2.warpAffine(self.image,np.float32([[1,0,.1*i],[0,1,0]]),(128,128),borderMode=cv2.BORDER_REFLECT)
                observer.update(frame,45,.2,.2*i,view=(1,2,3))
            self.assertGreater(observer.learner.n,5)
            observer.close()
            self.assertTrue(list(Path(folder).rglob('online-model.json')))
        worker=Background()
        worker.update(self.image,45,.2,1)
        worker.close()
        self.assertFalse(worker.thread.is_alive())

    def test_silent_water_is_not_recorded_and_a_full_recorder_says_so(self):
        def play(amps,**kw):
            with tempfile.TemporaryDirectory() as folder:
                observer=RelationalObserver(folder)
                observer.archive.max_bytes=kw.get('max_bytes',observer.archive.max_bytes)
                for i,amp in enumerate(amps):
                    frame=cv2.warpAffine(self.image,np.float32([[1,0,.1*(i%20)],[0,1,0]]),(128,128),borderMode=cv2.BORDER_REFLECT)
                    observer.update(frame,45,amp,.2*i,view=(1,2,3))
                observer.close()
                drives=[]
                for f in Path(folder).rglob('*.npz'):
                    with np.load(f,allow_pickle=False) as d:drives+=list(d['frame_drives'][:,:,1])
                return drives,observer.status()
        self.assertEqual(play([0.]*60)[0],[])
        sounding,status=play([0.]*30+[.2]*30+[0.]*30)
        self.assertGreater(len(sounding),4)
        self.assertNotIn('NOT RECORDING',status)
        self.assertLessEqual(len(sounding),9)   # the 6 s of sound and its edges, not the 18 s
        self.assertIn('NOT RECORDING',play([.2]*60,max_bytes=70000)[1])

    def test_recording_groups_stay_disjoint_and_future_images_are_refused(self):
        with self.assertRaises(ValueError):
            split_groups(['same clip']*10)
        split=split_groups(['a','b','c','d','a'])
        self.assertFalse(set(split['train']) & set(split['test']))
        self.assertFalse(set(split['validation']) & set(split['test']))
        with tempfile.TemporaryDirectory() as folder:
            archive=SessionArchive(folder)
            archive.source_group='one physical recording'
            archive.add(np.zeros((4,128,128),np.uint8),np.zeros(6),np.zeros(6),np.zeros(6),
                        2,1,times=[0,1,2,3],drives=np.zeros((4,2)))
            archive.flush()
            self.assertEqual(scan(folder),[])  # window includes target/future time
            archive.add(np.zeros((4,128,128),np.uint8),np.zeros(6),np.zeros(6),np.zeros(6),
                        5,1,times=[0,1,2,3],drives=np.zeros((4,2)))
            archive.flush()
            rows=scan(folder)
            self.assertEqual(len(rows),1)
            self.assertEqual(rows[0][1],'one physical recording')


if __name__=='__main__':
    unittest.main(verbosity=2)
