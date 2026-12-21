"""Learn which competing association survives a two-frame observation gap.

No score, identity, match winner or manually verified ball label is inferred.
An offline teacher sees all frames using bidirectional optical flow. Prediction
uses only the two observations immediately before the gap and the return frame.
"""
from collections import deque
from dataclasses import dataclass
import hashlib

import cv2 as cv
import numpy as np

from recording import Stop

WIDTH = 480
RADIUS = 18
PATCH = 5
TOLERANCE = 3.0
# Two possible outcomes for a dispute: constant-velocity projection vs
# highest correlation. Select using features known at the instant of return.
METHOD = 'gap-association-v1'


@dataclass
class Dispute:
    frame: int
    feature: np.ndarray
    errors: tuple
    distance: float


def flow(a, b, xy):
    args = dict(winSize=(15,15),maxLevel=2,
                criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT,20,.02))
    y, ok, err = cv.calcOpticalFlowPyrLK(a,b,xy,None,**args)
    x, valid, _ = cv.calcOpticalFlowPyrLK(b,a,y,None,**args)
    good = ok.ravel().astype(bool) & valid.ravel().astype(bool)
    good &= (np.linalg.norm(x-xy,axis=1) < .75) & (err.ravel() < 12)
    return y, good


def views(a, b, end):
    """Student proposals. These arguments deliberately exclude both missing frames."""
    # Avoid title bands, timestamps and borders. Only moving features.
    h, w = b.shape
    mask = cv.threshold(cv.absdiff(a,b),18,255,cv.THRESH_BINARY)[1]
    mask[:int(.20*h)] = mask[int(.82*h):] = 0
    mask[:,:30] = mask[:,-30:] = 0
    points = cv.goodFeaturesToTrack(b,48,.025,11,mask=mask,blockSize=5)
    if points is None:
        return []
    points = points.reshape(-1,2)
    prev, good = flow(b,a,points)
    found = []
    for xy, p, eligible in zip(points,prev,good):
        if not eligible:
            continue
        v = xy-p
        speed = float(np.linalg.norm(v))
        if not .85 <= speed <= 14:
            continue
        cv_pos = xy + 3*v
        x,y = np.rint(cv_pos).astype(int)
        border = RADIUS+PATCH
        if not border <= x < w-border or not border <= y < h-border:
            continue
        u,vv = xy.astype(int)
        if not PATCH <= vv < h-PATCH:
            continue
        tmpl = b[vv-PATCH:vv+PATCH+1,u-PATCH:u+PATCH+1]
        if tmpl.std() < 8:
            continue
        search = end[y-border:y+border+1,x-border:x+border+1]
        sim = cv.matchTemplate(search,tmpl,cv.TM_CCOEFF_NORMED)
        _,score,_,(ix,iy) = cv.minMaxLoc(sim)
        visual = np.array([x+ix-RADIUS,y+iy-RADIUS])
        delta = float(np.linalg.norm(cv_pos-visual))
        if delta < 4:
            continue
        at_motion = float(sim[RADIUS,RADIUS])
        sim[max(0,iy-2):iy+3,max(0,ix-2):ix+3] = -1
        movement = float(np.linalg.norm(visual-xy))
        feature = np.array([speed,delta,movement,score,at_motion,score-at_motion,
                            score-float(sim.max()),float(tmpl.std()),float(tmpl.mean()),
                            abs(movement-3*speed),float(np.dot(visual-xy,v))/(1+speed*movement)])
        found.append((xy,cv_pos,visual,feature,delta))
    return found


def disputes(frames, index):
    # t-1, t, [t+1, t+2], t+3
    previous, ref, hidden1, hidden2, end = frames
    options = views(previous,ref,end)
    if not options:
        return []
    origin = np.array([v[0] for v in options],dtype=np.float32)
    pos = origin.copy()
    ok = np.ones(len(options),dtype=bool)
    for a,b in ((ref,hidden1),(hidden1,hidden2),(hidden2,end)):
        nxt,valid = flow(a,b,pos)
        ok &= valid & (np.linalg.norm(nxt-pos,axis=1) <= 16)
        pos = nxt
    # Reject long round-trip drift. The teacher never labels an invisible
    # point by borrowing a location from one of the two student proposals.
    back = pos.copy()
    for a,b in ((end,hidden2),(hidden2,hidden1),(hidden1,ref)):
        back,valid = flow(a,b,back)
        ok &= valid
    ok &= np.linalg.norm(back-origin,axis=1) < 1
    result = []
    for (_,motion,visual,vec,delta), target,valid in zip(options,pos,ok):
        if not valid:
            continue
        errors = tuple(float(np.linalg.norm(point-target)) for point in (motion,visual))
        if min(errors) <= TOLERANCE and max(errors) > TOLERANCE:
            result.append(Dispute(index,vec,errors,delta))
    return result


def examples(path):
    cap = cv.VideoCapture(str(path))
    window = deque(maxlen=5)
    result, signatures = [], set()
    count = 0
    try:
        if not cap.isOpened():
            raise Stop('decoder_failed')
        fps = cap.get(cv.CAP_PROP_FPS)
        expected = cap.get(cv.CAP_PROP_FRAME_COUNT)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            if count > 90000:
                raise Stop('frame_cap')
            h,w = frame.shape[:2]
            height = round(h*WIDTH/w)
            if not 128 <= height <= 1024:
                raise Stop('unsupported_aspect')
            gray = cv.cvtColor(cv.resize(frame,(WIDTH,height),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            if count%10 == 1 and gray.std()>12:
                signatures.add(hashlib.sha256(cv.resize(gray,(48,32),interpolation=cv.INTER_AREA)).digest())
            if window and cv.absdiff(window[-1],gray).mean() > 25:
                window.clear()
            window.append(gray)
            # At most one observation window per five frames. No adjacent
            # windows share a pixel frame. Bound training cost for long inputs.
            if len(window)==5 and count % max(5,int(fps/5)) == 0:
                result.extend(disputes(window,count-1))
        if count < 30 or abs(expected-count)>2 or not 1<=fps<=120:
            raise Stop('bad_frame_count')
        return result, signatures, dict(frames=count,fps=round(fps,3),disputes=len(result),
                                        windows_with_dispute=len({d.frame for d in result}))
    finally:
        cap.release()


def matrix(rows):
    x = np.stack([r.feature for r in rows])
    if not np.isfinite(x).all():
        raise Stop('invalid_features')
    return x


def fit(rows):
    x = matrix(rows)
    y = np.array([r.errors[1] < r.errors[0] for r in rows],dtype=float)
    if min(y.sum(),len(y)-y.sum()) < 4 or len(rows)<24:
        raise Stop('insufficient_train_support')
    mean = x.mean(axis=0)
    scale = np.maximum(1e-6,x.std(axis=0))
    a = np.column_stack((np.ones(len(y)),(x-mean)/scale))
    beta = np.zeros(a.shape[1])
    penalty = np.eye(len(beta))*2
    penalty[0,0] = 0
    for _ in range(20):
        prob = 1/(1+np.exp(-np.clip(a @ beta,-30,30)))
        h = a.T @ ((prob*(1-prob))[:,None]*a)+penalty
        grad = a.T @ (prob-y) + penalty @ beta
        beta -= np.linalg.solve(h,grad)
        if np.linalg.norm(grad) < 1e-7:
            break
    return mean,scale,beta


def choose(model, features):
    mean,scale,beta = model
    return (beta[0]+((features-mean)/scale) @ beta[1:]>=0).astype(int)


def metrics(errors, decisions):
    selected = errors[np.arange(len(errors)),decisions]
    return dict(correct=int((selected<=TOLERANCE).sum()),n=len(selected),
                mean_px=round(float(selected.mean()),3),median_px=round(float(np.median(selected)),3))


def compare(train, validation):
    """Fit once, only on the first independent recording."""
    if len(validation)<12 or len({d.frame for d in validation})<5:
        raise Stop('insufficient_validation_support')
    model = fit(train)
    errors = np.asarray([r.errors for r in validation])
    visual = np.ones(len(validation),dtype=int)
    motion = np.zeros(len(validation),dtype=int)
    learned = choose(model,matrix(validation))
    # Report the first training disagreement unconditionally, including failures.
    first = train[0]
    selected = int(choose(model,first.feature[None])[0])
    disputed = dict(split='train',return_frame_zero_based=first.frame,
                    proposal_separation_px=round(first.distance,3),
                    motion_error_px=round(first.errors[0],3),visual_error_px=round(first.errors[1],3),
                    teacher='motion' if first.errors[0]<first.errors[1] else 'visual',
                    trained_choice=('motion','visual')[selected])
    return model, dict(method=METHOD,label='bidirectional_flow_proxy',width=WIDTH,tolerance_px=TOLERANCE,
                       masked_frames=2,train=len(train),parameters=len(model[-1]),example=disputed,
                       before=metrics(errors,motion),visual_only=metrics(errors,visual),
                       after=metrics(errors,learned),
                       fixed_motion=int(((errors[:,0]>TOLERANCE)&(learned==1)).sum()),
                       broke_motion=int(((errors[:,0]<=TOLERANCE)&(learned==1)).sum()),
                       promoted=False)
