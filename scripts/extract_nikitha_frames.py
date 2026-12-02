import cv2
from pathlib import Path
base = Path(r"C:\Users\ADS-Research-001\Desktop\LipSign\outputs\nikitha_demo")
desk = Path(r"C:\Users\ADS-Research-001\Desktop")
for name in ["nikitha_1_keypoints.mp4", "nikitha_2_heatmap.mp4",
             "nikitha_3_animated.mp4", "nikitha_4_photoreal_blur.mp4"]:
    cap = cv2.VideoCapture(str(base / name))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(name, n)
    for frac, label in [(0.05, "start"), (0.55, "letters")]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, img = cap.read()
        if ok:
            tag = name[len("nikitha_"):].replace(".mp4", "")
            tag = tag[2:] if tag.startswith("1_") or tag.startswith("2_") or tag.startswith("3_") or tag.startswith("4_") else tag
            out = desk / f"nikitha_{tag}_{label}.png"
            cv2.imwrite(str(out), img)
            print(" ", out)
