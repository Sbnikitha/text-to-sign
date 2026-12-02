import sys
sys.path.insert(0, '.')
import numpy as np
from src.fingerspell import lexical_sign
from src.asl_motion_check import check_gloss_motion, R_WRIST, L_WRIST
for g in ["BOOK", "CLASS", "EASY", "FOOD", "GIRL", "GOOD", "PLEASE", "WATER", "LOVE", "NOT", "TOMORROW", "WHO", "HOMEWORK", "THANK-YOU"]:
    pose = lexical_sign(g, 24)
    rw, lw = pose[:, R_WRIST], pose[:, L_WRIST]
    sep = np.linalg.norm(rw - lw, axis=1)
    print(g, "rw0", rw[0], "rw-1", rw[-1], "sep0/-1", sep[0], sep[-1], check_gloss_motion(g, pose))
