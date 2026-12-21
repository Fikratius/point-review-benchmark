import unittest

import cv2 as cv
import numpy as np

from learn import choose, compare, disputes, Dispute, fit, matrix, views
from recording import Stop


def sample(start):
    rng = np.random.default_rng(start)
    data = []
    for i in range(60):
        x = rng.normal(size=11)
        errors = (1,7) if x[2]>.1 else (8,.5)
        data.append(Dispute(5*i+start, x, errors, 7.5))
    return data


class LearningTests(unittest.TestCase):
    def test_isolation(self):
        train,control = sample(10),sample(100)
        one, result = compare(train,control)
        self.assertFalse(result['promoted'])
        self.assertEqual(result['parameters'],12)
        for row in control:
            row.errors = row.errors[::-1]
        two, other = compare(train,control)
        for a,b in zip(one,two):
            np.testing.assert_array_equal(a,b)
        self.assertEqual(result['after']['correct']+other['after']['correct'],60)
        self.assertEqual(len(choose(two,matrix(control))),60)

    def test_small_samples_block(self):
        with self.assertRaises(Stop):
            fit(sample(12)[:10])
        with self.assertRaises(Stop):
            compare(sample(8),sample(10)[:5])

    def test_teaching_frames_are_hidden(self):
        # A patch moves, then stops. Motion predicts continued movement.
        rng = np.random.default_rng(42)
        patch = rng.integers(30,240,(28,28),dtype=np.uint8)
        frames = []
        for x in [80,84,86,87,87]:
            im = np.zeros((180,320),np.uint8)
            im[90:118,x:x+28] = patch
            frames.append(im)
        self.assertGreater(len(views(frames[0],frames[1],frames[-1])),0)
        labelled = disputes(frames,4)
        self.assertGreater(len(labelled),0)
        self.assertLess(labelled[0].errors[1],labelled[0].errors[0])
        frames[2][:] = 0
        self.assertFalse(disputes(frames,4))
