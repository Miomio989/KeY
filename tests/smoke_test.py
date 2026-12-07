#!/usr/bin/env python3
"""
KeY - headless smoke test (SDL dummy drivers).  Drives every scene with scripted input, checks for
crashes and timing, and writes screenshots to ./screenshots/test_*.png

    python tests/smoke_test.py
"""
import os
import sys
import time

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame  # noqa: E402
from keygame import app as appmod  # noqa: E402
from keygame.core import Frame, IW, IH  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'screenshots')
os.makedirs(OUT, exist_ok=True)


class Script:
    """Scripted P1 input: list of (ticks, held-dirs/buttons string). Buttons are pressed on first tick."""

    def __init__(self, ctrl):
        self.ctrl, self.q, self.cur = ctrl, [], None
        self.left = 0
        self.prev = set()

    def add(self, ticks, keys=''):
        self.q.append((ticks, set(keys.split())))
        return self

    def poll(self):
        if self.left <= 0:
            if self.q:
                self.left, self.cur = self.q.pop(0)
            else:
                self.cur, self.left = set(), 1
        self.left -= 1
        k = self.cur
        held = {b for b in k if b in ('light', 'medium', 'heavy', 'kick', 'throw', 'super')}
        f = Frame(left='left' in k, right='right' in k, up='up' in k, down='down' in k, held=held,
                  pressed=held - self.prev)
        self.prev = held
        return f


def shot(app, name):
    pygame.image.save(pygame.transform.scale(app.gfx.canvas, (IW * 2, IH * 2)), os.path.join(OUT, 'test_%s.png' % name))


def run(app, ticks, every=None, tag=None, nav=()):
    t0 = time.perf_counter()
    for i in range(ticks):
        for n in (nav if i == 0 else ()):
            app.controls.nav_events.append(n)
        app.step()
        if every and i % every == every - 1:
            app.render()
            shot(app, '%s_%03d' % (tag, i))
    return (time.perf_counter() - t0) / max(1, ticks) * 1000


def main():
    args = appmod.argparse.Namespace(fullscreen=False, mute=True, no_vsync=True, debug=False, p1=None, p2=None, stage=None)
    app = appmod.App(args)
    # title -> menu -> char select -> stage select -> vs -> fight
    app.fade = 0
    app.render(); shot(app, '01_title')
    app.controls.nav_events.append('ok'); run(app, 40)
    app.render(); shot(app, '02_menu')
    run(app, 1, nav=['ok']); run(app, 40)
    app.render(); shot(app, '03_charselect_p1')
    run(app, 1, nav=['ok']); run(app, 5)
    app.render(); shot(app, '04_charselect_p2')
    run(app, 1, nav=['ok']); run(app, 40)
    app.render(); shot(app, '05_stagesel')
    run(app, 1, nav=['right']); run(app, 3)
    run(app, 1, nav=['left']); run(app, 3)
    run(app, 1, nav=['ok']); run(app, 40)
    app.render(); shot(app, '06_vs')
    run(app, 200)
    scene = app.scene
    assert scene.__class__.__name__ == 'Fight', scene
    print('fight scene reached')
    scr = Script(app.controls)
    app.controls.poll = scr.poll
    # intro, then moves
    run(app, 75)
    app.render(); shot(app, '07_fight_start')
    scr.add(50, 'right').add(1, 'light').add(20).add(1, 'medium').add(30).add(1, 'heavy').add(40)
    ms = run(app, 160)
    app.render(); shot(app, '08_fight_attacks')
    f1, f2 = scene.f
    print('after normals: p1 life %d p2 life %d meter %d/%d' % (f1.life, f2.life, f1.meter, f2.meter))
    # special QCF + light
    scr.add(8, 'down').add(6, 'down right').add(2, 'right').add(1, 'right light').add(60)
    run(app, 40, every=8, tag='09_special')
    run(app, 60)
    # jump attacks, crouch, dash, throw
    scr.add(1, 'up right').add(10, 'up right').add(1, 'up right light').add(60)
    run(app, 70, every=14, tag='10_jump')
    scr.add(30, 'down').add(1, 'down kick').add(40)
    run(app, 60)
    scr.add(2, 'right').add(2).add(2, 'right').add(30)
    run(app, 40)
    scr.add(1, 'throw').add(60)
    run(app, 80, every=20, tag='11_throw')
    f1.meter = 3000
    scr.add(1, 'super').add(120)
    run(app, 20, every=10, tag='12_super')
    run(app, 100, every=50, tag='13_super_after')
    print('p1 life %d p2 life %d  state %s/%s' % (f1.life, f2.life, f1.state, f2.state))
    # force a KO to test round flow
    f2.life = 1
    f2.x = f1.x + 60; f2.set_state('idle'); f2.h = 0; f2.vy = 0; f2.invuln = 0
    f1.set_state('idle'); f1.h = 0; f1.vy = 0
    scr.add(30).add(1, 'light').add(1, 'light').add(300)
    for _ in range(600):
        app.step()
        if scene.phase in ('ko', 'win'):
            break
    app.render(); shot(app, '14_ko')
    for _ in range(600):
        app.step()
        if scene.phase == 'win':
            break
    app.render(); shot(app, '15_win')
    for _ in range(400):
        app.step()
        if scene.round_no == 2:
            break
    print('round', scene.round_no, 'wins', f1.wins, f2.wins)
    # pause
    app.controls.nav_events.append('pause'); app.step(); app.render(); shot(app, '16_pause')
    # timing
    t0 = time.perf_counter()
    for _ in range(120):
        app.step(); app.render()
    dt = (time.perf_counter() - t0) / 120 * 1000
    print('avg frame (logic+render+scale, dummy driver): %.2f ms' % dt)
    print('SMOKE TEST OK')


if __name__ == '__main__':
    main()
