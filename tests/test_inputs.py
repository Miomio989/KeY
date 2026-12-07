#!/usr/bin/env python3
"""Unit test of the motion-input recogniser (no window needed):  python tests/test_inputs.py"""
import os, sys
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy'); os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from keygame.fighter import Fighter, M_QCF, M_QCF_FAST, M_QCB, M_DP, M_DP_FAST, M_SUPER


class F(Fighter):
    def __init__(self):
        self.hist, self.tick_n = [(0, 5)], 0


def feed(seq, gap=3):
    f = F()
    for d in seq:
        f.tick_n += gap
        f.hist.append((f.tick_n, d))
    f.tick_n += 2
    return f


checks = [
    ('QCF 236', feed([2, 3, 6]), M_QCF, True), ('QCF sloppy 2 6', feed([2, 6], 2), M_QCF_FAST, True),
    ('QCB 214', feed([2, 1, 4]), M_QCB, True), ('DP 623', feed([6, 2, 3]), M_DP, True),
    ('DP shortcut 6 3', feed([6, 3], 2), M_DP_FAST, True), ('super 236236', feed([2, 3, 6, 2, 3, 6], 2), M_SUPER, True),
    ('QCF is not QCB', feed([2, 3, 6]), M_QCB, False), ('walk fwd is not QCF', feed([6]), M_QCF, False),
    ('QCB is not DP', feed([2, 1, 4]), M_DP, False),
]
bad = 0
for name, f, seq, want in checks:
    got = f.motion(seq, 40)
    print(('ok  ' if got == want else 'FAIL'), name)
    bad += got != want
sys.exit(bad)
