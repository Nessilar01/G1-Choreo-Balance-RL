# แบ่งการเทรนเป็น 12 ช่วง แล้วพิมพ์ค่าเฉลี่ยในแต่ละช่วง (ลด noise)
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

logdir, tags = sys.argv[1], sys.argv[2:]
files = glob.glob(f"{logdir}/**/events.out.tfevents.*", recursive=True)
ea = EventAccumulator(files[0].rsplit("/", 1)[0], size_guidance={"scalars": 0})
ea.Reload()
for tag in tags:
    ev = ea.Scalars(tag)
    v = np.array([e.value for e in ev]); st = np.array([e.step for e in ev])
    for cv, cs in zip(np.array_split(v, 12), np.array_split(st, 12)):
        print(f"{tag:35s} iter {cs[0]:5d}-{cs[-1]:5d}  mean={cv.mean():9.3f}")
