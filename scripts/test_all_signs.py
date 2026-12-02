import sys
sys.path.insert(0, '.')
from src.fingerspell import SIGN_SPECS, lexical_sign
from src.asl_motion_check import check_gloss_motion

fails = []
for g in sorted(SIGN_SPECS):
    pose = lexical_sign(g, 24)
    r = check_gloss_motion(g, pose)
    status = "OK " if r["match"] == True else ("?? " if r["match"] is None else "FAIL")
    print(f"{status} {g:12s} {r['reason'][:110]}")
    if r["match"] != True:
        fails.append(g)
print(f"\n{len(SIGN_SPECS)-len(fails)}/{len(SIGN_SPECS)} pass; fails={fails}")
