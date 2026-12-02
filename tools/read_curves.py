# อ่านค่าสเกลาร์จาก tensorboard event file แล้วเทียบ "ต้น" กับ "ท้าย"
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

logdir = sys.argv[1]
# หาไฟล์ event ที่ไหนก็ได้ใต้ logdir (ผมยังไม่รู้โครงโฟลเดอร์ที่แน่ชัด)
files = glob.glob(f"{logdir}/**/events.out.tfevents.*", recursive=True)
assert files, "ไม่เจอไฟล์ event"
ea = EventAccumulator(files[0].rsplit("/", 1)[0], size_guidance={"scalars": 0})
ea.Reload()

for tag in sorted(ea.Tags()["scalars"]):
    # กรองเฉพาะค่าที่สนใจ: error, ค่าเทรนรวม, ความยาว episode
    if not any(k in tag for k in ("error", "Train", "length", "Loss")):
        continue
    v = np.array([e.value for e in ea.Scalars(tag)])
    n = max(1, len(v) // 20)  # เฉลี่ย 5% แรก/ท้าย เพื่อลด noise
    print(f"{tag:55s} start={v[:n].mean():10.4f}  end={v[-n:].mean():10.4f}")
