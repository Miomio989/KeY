"""
KeY - core services: configuration, renderer (640x360 -> nearest x2 -> 1280x720), bitmap fonts,
audio (SFX) and input devices.
"""
import json
import math
import os
from pathlib import Path

import pygame

VERSION = '0.00.0.6'
TITLE = 'Keurimseun Yuporia'
IW, IH = 640, 360          # internal framebuffer (half of 720p)
SCALE = 2                  # nearest-neighbour upscale -> 1280x720
FPS = 60
TICK_MS = 1000.0 / 60.0

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / 'assets' / 'game'
UI = ASSETS / 'ui'


# ----------------------------------------------------------------------------------------------
# bitmap fonts (pre-rendered, bevelled atlases from dev_assets/pipeline_game/ui_art.py)
# ----------------------------------------------------------------------------------------------
class BitmapFont:
    def __init__(self, atlas, meta):
        self.atlas = atlas
        self.g = meta['glyphs']
        self.h = meta['h']
        self.pad = meta['pad']
        self.cache = {}

    def width(self, text):
        g = self.g
        sp = g.get(' ')
        return int(round(sum((g.get(c) or sp)[4] for c in text)))

    def render(self, text):
        s = self.cache.get(text)
        if s is None:
            g = self.g
            sp = g.get(' ')
            w = self.width(text) + 2 * self.pad + 2
            s = pygame.Surface((w, self.h), pygame.SRCALPHA)
            pen = 0.0
            for ch in text:
                e = g.get(ch) or sp
                s.blit(self.atlas, (int(round(pen)), 0), (e[0], e[1], e[2], e[3]))
                pen += e[4]
            if len(self.cache) > 600:
                self.cache.clear()
            self.cache[text] = s
        return s

    def draw(self, dst, text, x, y, align='l'):
        if not text:
            return
        s = self.render(text)
        w = self.width(text)
        if align == 'c':
            x -= w // 2
        elif align == 'r':
            x -= w
        dst.blit(s, (int(x) - self.pad, int(y) - self.pad))


def nine_slice(src, w, h, b):
    sw, sh = src.get_size()
    out = pygame.Surface((w, h), pygame.SRCALPHA)
    xs = [(0, b, 0, b), (b, w - b, b, sw - b), (w - b, w, sw - b, sw)]
    ys = [(0, b, 0, b), (b, h - b, b, sh - b), (h - b, h, sh - b, sh)]
    for dy0, dy1, sy0, sy1 in ys:
        for dx0, dx1, sx0, sx1 in xs:
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            piece = src.subsurface((sx0, sy0, sx1 - sx0, sy1 - sy0))
            if piece.get_size() != (dx1 - dx0, dy1 - dy0):
                piece = pygame.transform.scale(piece, (dx1 - dx0, dy1 - dy0))
            out.blit(piece, (dx0, dy0))
    return out


class Gfx:
    """Owns the window and the internal canvas. Everything is drawn on `canvas` at 640x360."""

    def __init__(self, fullscreen=False, vsync=True):
        pygame.display.set_caption(f'{TITLE}  v{VERSION}')
        size = (IW * SCALE, IH * SCALE)
        self.screen = None
        attempts = [(pygame.SCALED | (pygame.FULLSCREEN if fullscreen else 0), 1 if vsync else 0),
                    (pygame.SCALED, 0), (0, 0)]
        for flags, vs in attempts:
            try:
                self.screen = pygame.display.set_mode(size, flags, vsync=vs)
                break
            except Exception:
                continue
        self.canvas = pygame.Surface((IW, IH)).convert()
        self._img = {}
        self._flip = {}
        self._nine = {}
        self.fonts = {}
        meta = json.loads((UI / 'fonts.json').read_text())
        for name, m in meta.items():
            self.fonts[name] = BitmapFont(pygame.image.load(str(UI / f'font_{name}.png')).convert_alpha(), m)
        self.layout = json.loads((UI / 'layout.json').read_text())
        self.shake = 0.0

    def present(self):
        if self.screen.get_size() == (IW * SCALE, IH * SCALE):
            pygame.transform.scale(self.canvas, self.screen.get_size(), self.screen)
        else:
            pygame.transform.scale(self.canvas, self.screen.get_size(), self.screen)
        pygame.display.flip()

    # ---- assets ----------------------------------------------------------------------------
    def img(self, path, alpha=True):
        key = (str(path), alpha)
        s = self._img.get(key)
        if s is None:
            p = Path(path)
            if not p.is_absolute():
                p = UI / p
            s = pygame.image.load(str(p))
            s = s.convert_alpha() if alpha else s.convert()
            self._img[key] = s
        return s

    def ui(self, name):
        return self.img(UI / f'{name}.png')

    def flipped(self, surf):
        s = self._flip.get(id(surf))
        if s is None:
            s = pygame.transform.flip(surf, True, False)
            self._flip[id(surf)] = s
        return s

    def nine(self, name, w, h, border=16):
        k = (name, w, h)
        s = self._nine.get(k)
        if s is None:
            s = nine_slice(self.ui(name), w, h, border)
            self._nine[k] = s
        return s

    def text(self, font, text, x, y, align='l', dst=None):
        self.fonts[font].draw(dst or self.canvas, text, x, y, align)

    def tw(self, font, text):
        return self.fonts[font].width(text)


# ----------------------------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------------------------
class Audio:
    def __init__(self, enabled=True):
        self.ok = False
        self.snd = {}
        self.master = 0.8
        if not enabled:
            return
        try:
            pygame.mixer.init(44100, -16, 1, 512)
            pygame.mixer.set_num_channels(24)
            self.ok = True
        except Exception:
            return
        d = ASSETS / 'sfx'
        if d.exists():
            for f in sorted(d.glob('*.wav')):
                try:
                    self.snd[f.stem] = pygame.mixer.Sound(str(f))
                except Exception:
                    pass

    def play(self, name, vol=1.0):
        if not self.ok:
            return
        s = self.snd.get(name)
        if s is not None:
            s.set_volume(max(0.0, min(1.0, vol * self.master)))
            s.play()


# ----------------------------------------------------------------------------------------------
# input
# ----------------------------------------------------------------------------------------------
K = pygame
KEYMAPS = {
    # slot 0 = player 1 (WASD or arrows; J K L / Z X C slashes, U/V kick, I/B throw, O/N super)
    0: {'up': (K.K_w, K.K_UP), 'down': (K.K_s, K.K_DOWN), 'left': (K.K_a, K.K_LEFT), 'right': (K.K_d, K.K_RIGHT),
        'light': (K.K_j, K.K_z), 'medium': (K.K_k, K.K_x), 'heavy': (K.K_l, K.K_c), 'kick': (K.K_u, K.K_v),
        'throw': (K.K_i, K.K_b), 'super': (K.K_o, K.K_n)},
}
NAV_KEYS = {
    'up': (K.K_UP, K.K_w), 'down': (K.K_DOWN, K.K_s), 'left': (K.K_LEFT, K.K_a), 'right': (K.K_RIGHT, K.K_d),
    'ok': (K.K_RETURN, K.K_SPACE, K.K_j, K.K_z, K.K_KP_ENTER), 'back': (K.K_ESCAPE, K.K_BACKSPACE, K.K_k, K.K_x),
    'start': (K.K_RETURN, K.K_KP_ENTER), 'pause': (K.K_ESCAPE, K.K_RETURN, K.K_p),
}
BUTTONS = ('light', 'medium', 'heavy', 'kick', 'throw', 'super')
JOY_BUTTONS = {0: 'light', 1: 'medium', 2: 'heavy', 3: 'kick', 4: 'throw', 5: 'super'}


class Frame:
    """One tick of player input in ABSOLUTE screen terms."""
    __slots__ = ('left', 'right', 'up', 'down', 'pressed', 'held')

    def __init__(self, left=False, right=False, up=False, down=False, pressed=(), held=()):
        self.left, self.right, self.up, self.down = left, right, up, down
        self.pressed = set(pressed)
        self.held = set(held)


NEUTRAL = Frame()


class Controls:
    """Keyboard (+ first gamepad) for player slot 0, and menu navigation events."""

    def __init__(self):
        self.pending = set()
        self.joys = []
        try:
            pygame.joystick.init()
            for i in range(pygame.joystick.get_count()):
                j = pygame.joystick.Joystick(i)
                j.init()
                self.joys.append(j)
        except Exception:
            pass
        self.nav_events = []
        self._axis = {}

    def feed(self, ev):
        """Translate a pygame event into pending presses + navigation events."""
        if ev.type == pygame.KEYDOWN:
            for b in BUTTONS:
                if ev.key in KEYMAPS[0][b]:
                    self.pending.add(b)
            for a, keys in NAV_KEYS.items():
                if ev.key in keys:
                    self.nav_events.append(a)
        elif ev.type == pygame.JOYBUTTONDOWN:
            b = JOY_BUTTONS.get(ev.button)
            if b:
                self.pending.add(b)
            if ev.button in (0, 2):
                self.nav_events.append('ok')
            elif ev.button in (1, 3):
                self.nav_events.append('back')
            elif ev.button in (7, 9):
                self.nav_events += ['start', 'pause']
        elif ev.type == pygame.JOYHATMOTION:
            x, y = ev.value
            for cond, a in ((x < 0, 'left'), (x > 0, 'right'), (y > 0, 'up'), (y < 0, 'down')):
                if cond:
                    self.nav_events.append(a)
        elif ev.type == pygame.JOYAXISMOTION and ev.axis in (0, 1):
            key = (ev.joy if hasattr(ev, 'joy') else 0, ev.axis)
            prev = self._axis.get(key, 0)
            self._axis[key] = ev.value
            if abs(ev.value) > 0.6 and abs(prev) <= 0.6:
                if ev.axis == 0:
                    self.nav_events.append('right' if ev.value > 0 else 'left')
                else:
                    self.nav_events.append('down' if ev.value > 0 else 'up')

    def take_nav(self):
        ev, self.nav_events = self.nav_events, []
        return ev

    def poll(self):
        keys = pygame.key.get_pressed()
        km = KEYMAPS[0]
        f = Frame(
            left=any(keys[k] for k in km['left']), right=any(keys[k] for k in km['right']),
            up=any(keys[k] for k in km['up']), down=any(keys[k] for k in km['down']),
            held={b for b in BUTTONS if any(keys[k] for k in km[b])})
        for j in self.joys:
            try:
                hx, hy = (j.get_hat(0) if j.get_numhats() else (0, 0))
                ax, ay = j.get_axis(0), j.get_axis(1)
                f.left |= hx < 0 or ax < -0.5
                f.right |= hx > 0 or ax > 0.5
                f.up |= hy > 0 or ay < -0.5
                f.down |= hy < 0 or ay > 0.5
                for bi, b in JOY_BUTTONS.items():
                    if bi < j.get_numbuttons() and j.get_button(bi):
                        f.held.add(b)
            except Exception:
                pass
        f.pressed = set(self.pending)
        self.pending.clear()
        return f
