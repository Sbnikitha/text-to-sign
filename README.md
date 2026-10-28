# text to sign

Writeup and code for turning an English sentence into a sign video.

Open `text-to-sign-architecture.html` in a browser. That file is the plan: a gloss model, fingerspelling, a pose model, then an avatar. How2Sign counts in there are 31,128 train, 1,741 validation, and 2,322 test.

What I can run today is smaller than that plan. `generate_sign.py` finds the closest How2Sign validation sentence and copies that signer clip. `text_to_sign.py` only covers a fixed set of sentence patterns. The notebook trains the English-to-gloss network.

The validation sentence list is `Dataset/How2sign/how2sign_realigned_val.csv`. The clips and the Python environment stay on my computer.
