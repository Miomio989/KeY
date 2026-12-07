"""
KeY - application: window, fixed 60 Hz logic loop, scene manager, screenshots.
"""
import argparse
import os
import random
import sys
import time

import pygame

from .core import Audio, Controls, Gfx, FPS, IW, IH, TICK_MS, VERSION, TITLE, ROOT


class App:
    def __init__(self, args):
        pygame.init()
        self.args = args
        self.gfx = Gfx(fullscreen=args.fullscreen, vsync=not args.no_vsync)
        self.audio = Audio(enabled=not args.mute)
        self.controls = Controls()
        self.rng = random.Random()
        self._sprites = {}
        self.sel = {'p1': 0, 'p2': 1, 'stage': 0, 'stage_id': None}
        self.scene = None
        self.pending = None
        self.fade = 255
        self.fade_dir = -1
        self.running = True
        self.debug = args.debug
        self.fullscreen = args.fullscreen
        self.fade_surf = pygame.Surface((IW, IH))
        self.clock = pygame.time.Clock()
        self.fps = 0.0
        self.shots = 0
        from .characters import ROSTER
        if args.p1 is not None or args.p2 is not None or args.stage is not None:
            self.sel['p1'] = (args.p1 or 0) % len(ROSTER)
            self.sel['p2'] = (args.p2 if args.p2 is not None else 1) % len(ROSTER)
            ids = sorted(p.name for p in (ROOT / 'assets' / 'game' / 'stages').iterdir() if p.is_dir())
            self.sel['stage_id'] = ids[(args.stage or 0) % len(ids)]
            self.scene = self.make('fight')
        else:
            self.scene = self.make('title')

    # ---- scene management ---------------------------------------------------------------------
    def sprites(self, cid):
        s = self._sprites.get(cid)
        if s is None:
            from .characters import SpriteSet
            s = self._sprites[cid] = SpriteSet(cid)
        return s

    def make(self, name, *a):
        from . import menus
        from .characters import ROSTER
        from .fight import Fight
        if name == 'title':
            return menus.Title(self)
        if name == 'menu':
            return menus.MainMenu(self)
        if name == 'charselect':
            return menus.CharSelect(self)
        if name == 'stagesel':
            return menus.StageSelect(self)
        if name == 'vs':
            return menus.VSScreen(self)
        if name in ('fight', 'restart'):
            f = Fight(self, [ROSTER[self.sel['p1']]['id'], ROSTER[self.sel['p2']]['id']], self.sel['stage_id'])
            f.debug = self.debug
            return f
        if name == 'result':
            return menus.Result(self, a[0], a[1])
        raise KeyError(name)

    def goto(self, tup):
        if tup[0] == 'quit':
            self.running = False
            return
        self.pending = tup
        self.fade_dir = 1

    def _advance_fade(self):
        if self.fade_dir > 0:
            self.fade = min(255, self.fade + 36)
            if self.fade >= 255 and self.pending is not None:
                t, self.pending = self.pending, None
                self.scene = self.make(t[0], *t[1:])
                self.fade_dir = -1
        elif self.fade_dir < 0:
            self.fade = max(0, self.fade - 24)

    # ---- helpers ------------------------------------------------------------------------------
    def screenshot(self):
        d = ROOT / 'screenshots'
        d.mkdir(exist_ok=True)
        self.shots += 1
        p = d / ('key_%s_%02d.png' % (time.strftime('%Y%m%d_%H%M%S'), self.shots))
        pygame.image.save(pygame.transform.scale(self.gfx.canvas, (IW * 2, IH * 2)), str(p))

    def toggle_fullscreen(self):
        try:
            pygame.display.toggle_fullscreen()
            self.fullscreen = not self.fullscreen
        except Exception:
            pass

    def handle_events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_F11 or (ev.key == pygame.K_RETURN and ev.mod & pygame.KMOD_ALT):
                    self.toggle_fullscreen()
                    continue
                if ev.key == pygame.K_F12:
                    self.screenshot()
                    continue
                if ev.key == pygame.K_F1:
                    self.debug = not self.debug
                    if hasattr(self.scene, 'debug'):
                        self.scene.debug = self.debug
                    continue
            self.controls.feed(ev)

    def step(self):
        """One logic tick."""
        self.scene.update()
        ns = getattr(self.scene, 'next_scene', None)
        if ns is not None and self.pending is None:
            self.scene.next_scene = None
            self.goto(ns)
        self._advance_fade()

    def render(self):
        self.scene.draw()
        if self.fade > 0:
            self.fade_surf.set_alpha(self.fade)
            self.gfx.canvas.blit(self.fade_surf, (0, 0))
        if self.debug:
            self.gfx.text('small_white', '%d FPS' % self.fps, IW - 6, IH - 14, 'r')
        self.gfx.present()

    def run(self):
        acc = 0.0
        last = time.perf_counter()
        while self.running:
            self.handle_events()
            now = time.perf_counter()
            acc = min(acc + (now - last) * 1000.0, TICK_MS * 5)
            last = now
            while acc >= TICK_MS:
                self.step()
                acc -= TICK_MS
            self.render()
            self.clock.tick(FPS)
            self.fps = self.clock.get_fps()
        pygame.quit()


def main(argv=None):
    ap = argparse.ArgumentParser(description='%s  v%s' % (TITLE, VERSION))
    ap.add_argument('--fullscreen', action='store_true', help='start fullscreen (F11 toggles)')
    ap.add_argument('--mute', action='store_true', help='disable sound')
    ap.add_argument('--no-vsync', action='store_true')
    ap.add_argument('--debug', action='store_true', help='show FPS and hit/hurt boxes (F1 toggles)')
    ap.add_argument('--p1', type=int, help='dev: start a match directly (fighter index)')
    ap.add_argument('--p2', type=int)
    ap.add_argument('--stage', type=int)
    args = ap.parse_args(argv)
    App(args).run()
