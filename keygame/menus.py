"""
KeY - menu scenes: title, main menu, controls, fighter select, stage select, VS screen, result screen.
All screens are drawn on the 640x360 internal canvas with the pre-rendered UI atlases.
"""
import json
import math
import random

import pygame

from .core import ASSETS, IW, IH, VERSION

_DIM = {}


def draw_dim(c, alpha):
    s = _DIM.get(alpha)
    if s is None:
        s = pygame.Surface((IW, IH))
        s.set_alpha(alpha)
        _DIM[alpha] = s
    c.blit(s, (0, 0))


class MenuList:
    def __init__(self, items, cx, y, w=168, gap=5, enabled=None):
        self.items, self.cx, self.y, self.w, self.gap = items, cx, y, w, gap
        self.sel = 0

    def handle(self, nav, audio):
        for n in nav:
            if n == 'up':
                self.sel = (self.sel - 1) % len(self.items)
                audio.play('ui_move')
            elif n == 'down':
                self.sel = (self.sel + 1) % len(self.items)
                audio.play('ui_move')
            elif n == 'ok':
                audio.play('ui_select')
                return self.sel
        return None

    def draw(self, g):
        c = g.canvas
        nb, sb = g.ui('btn_normal'), g.ui('btn_selected')
        for i, it in enumerate(self.items):
            x = self.cx - self.w // 2
            y = self.y + i * (24 + self.gap)
            on = i == self.sel
            c.blit(sb if on else nb, (x, y))
            g.text('ui_gold' if on else 'ui_white', it, self.cx, y + 6, 'c')


CONTROLS = [
    ('MOVE', 'W A S D  or  ARROW KEYS'),
    ('SLASH  LIGHT / MEDIUM / HEAVY', 'J  K  L     (or Z  X  C)'),
    ('KICK  /  THROW  /  SUPER', 'U / I / O     (or V / B / N)'),
    ('WALK / BLOCK', 'Forward / hold BACK (low blocks: hold DOWN-BACK)'),
    ('DASH  /  RUN  /  BACKSTEP', 'tap FORWARD twice (hold to run) / tap BACK twice'),
    ('JUMP  /  CROUCH', 'UP (or UP-FORWARD / UP-BACK)  /  DOWN'),
    ('SPECIAL 1', 'DOWN, DOWN-FWD, FWD + any slash'),
    ('SPECIAL 2', 'DOWN, DOWN-BACK, BACK + any slash'),
    ('SPECIAL 3 (rising)', 'FWD, DOWN, DOWN-FWD + any slash'),
    ('SUPER (1 meter stock)', 'press SUPER, or two Special-1 motions + HEAVY'),
    ('CANCELS', 'Light/Medium chain upward; normals cancel into specials'),
    ('SYSTEM', 'ESC pause   F1 hitboxes   F11 fullscreen   F12 shot'),
]


def draw_controls_panel(g):
    c = g.canvas
    c.blit(g.nine('panel9', 600, 322), (20, 20))
    g.text('title', 'CONTROLS', IW // 2, 32, 'c')
    y = 56
    for a, b in CONTROLS:
        g.text('small_gold', a, 44, y)
        g.text('small_white', b, 210, y)
        y += 20
    g.text('small_grey', 'Press any button to close', IW // 2, 330, 'c')


class Backdrop:
    """Animated menu background: brocade plate + drifting embers."""

    def __init__(self, g):
        self.g = g
        self.bg = g.ui('menu_bg')
        self.rng = random.Random(7)
        self.em = [[self.rng.uniform(0, IW), self.rng.uniform(0, IH), self.rng.uniform(0.15, 0.6), self.rng.uniform(0, 6.3),
                    self.rng.choice([(255, 150, 60), (255, 90, 70), (255, 210, 120)])] for _ in range(46)]
        self.t = 0

    def update(self):
        self.t += 1
        for e in self.em:
            e[1] -= e[2]
            e[0] += math.sin(self.t * 0.02 + e[3]) * 0.25
            if e[1] < -4:
                e[1] = IH + 4
                e[0] = self.rng.uniform(0, IW)

    def draw(self):
        c = self.g.canvas
        c.blit(self.bg, (0, 0))
        for x, y, s, p, col in self.em:
            c.set_at((int(x), int(y)), col)
            if s > 0.4:
                c.set_at((int(x) + 1, int(y)), col)


class Scene:
    next_scene = None

    def __init__(self, app):
        self.app = app
        self.g, self.audio, self.controls = app.gfx, app.audio, app.controls
        self.t = 0


class Title(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.bd = Backdrop(self.g)

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        nav = self.controls.take_nav()
        if any(n in nav for n in ('start', 'ok')):
            self.audio.play('ui_start')
            self.next_scene = ('menu',)

    def draw(self):
        g = self.g
        self.bd.draw()
        logo = g.ui('logo')
        bob = int(math.sin(self.t * 0.04) * 2)
        g.canvas.blit(logo, ((IW - logo.get_width()) // 2, 50 + bob))
        if (self.t // 30) % 2 == 0:
            g.text('banner', 'PRESS START', IW // 2, 232, 'c')
        g.text('small_grey', 'v%s   PLAYER VS CPU   |   (C) KeY PROJECT' % VERSION, IW // 2, 326, 'c')


class MainMenu(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.bd = Backdrop(self.g)
        self.menu = MenuList(['PLAYER VS CPU', 'CONTROLS', 'QUIT'], IW // 2, 196)
        self.show = False

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        nav = self.controls.take_nav()
        if self.show:
            if nav:
                self.show = False
                self.audio.play('ui_back')
            return
        if 'back' in nav:
            self.audio.play('ui_back')
            self.next_scene = ('title',)
            return
        s = self.menu.handle(nav, self.audio)
        if s == 0:
            self.next_scene = ('charselect',)
        elif s == 1:
            self.show = True
        elif s == 2:
            self.next_scene = ('quit',)

    def draw(self):
        g = self.g
        self.bd.draw()
        g.canvas.blit(g.ui('logo'), ((IW - 460) // 2, 22))
        if self.show:
            draw_dim(g.canvas, 120)
            draw_controls_panel(g)
        else:
            self.menu.draw(g)
            g.text('small_grey', 'UP / DOWN select     ENTER confirm     ESC back', IW // 2, 324, 'c')


class CharSelect(Scene):
    def __init__(self, app):
        super().__init__(app)
        from .characters import ROSTER
        self.roster = ROSTER
        self.bd = Backdrop(self.g)
        self.cur = app.sel['p1'] % len(ROSTER)
        self.phase = 0
        self.p1 = None
        self.heads = {}
        for ch in ROSTER:
            hp = app.sprites(ch['id']).portrait_head
            self.heads[ch['id']] = pygame.transform.smoothscale(hp, (52, 52))

    def tile_x(self, i):
        return IW // 2 + (i - 1) * 70 - 31 + 0

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        n = len(self.roster) + 1
        for ev in self.controls.take_nav():
            if ev == 'left':
                self.cur = (self.cur - 1) % n
                self.audio.play('ui_move')
            elif ev == 'right':
                self.cur = (self.cur + 1) % n
                self.audio.play('ui_move')
            elif ev == 'ok':
                pick = self.cur if self.cur < len(self.roster) else self.app.rng.randrange(len(self.roster))
                self.audio.play('ui_ready')
                if self.phase == 0:
                    self.p1 = pick
                    self.app.sel['p1'] = pick
                    self.phase = 1
                    self.cur = 1 if pick == 0 else 0
                else:
                    self.app.sel['p2'] = pick
                    self.next_scene = ('stagesel',)
            elif ev == 'back':
                self.audio.play('ui_back')
                if self.phase == 1:
                    self.phase = 0
                    self.cur = self.p1
                else:
                    self.next_scene = ('menu',)

    def _fighter(self, side, idx, active):
        g = self.g
        x = 150 if side == 0 else IW - 150
        if idx is None or idx >= len(self.roster):
            g.text('banner', '?', x, 150, 'c')
            return
        ch = self.roster[idx]
        spr = self.app.sprites(ch['id'])
        n = spr.count('selection')
        fi = int(self.t * 16.667 / spr.ms('selection')) % n
        surf, ox, oy = spr.frame('selection', fi, side == 1)
        g.canvas.blit(surf, (x + ox, 262 + oy))
        al = 'l' if side == 0 else 'r'
        tx = 20 if side == 0 else IW - 20
        g.text('title', ch['name'], tx, 44, al)
        g.text('ui_gold', ch['title'], tx, 62, al)
        for k, line in enumerate(ch['bio']):
            g.text('small_white', line, tx, 82 + k * 12, al)

    def draw(self):
        g = self.g
        c = g.canvas
        self.bd.draw()
        head = 'PLAYER 1  -  CHOOSE YOUR FIGHTER' if self.phase == 0 else 'CHOOSE YOUR OPPONENT  (CPU)'
        g.text('title', head, IW // 2, 12, 'c')
        cur_idx = self.cur if self.cur < len(self.roster) else None
        if self.phase == 0:
            self._fighter(0, cur_idx, True)
            self._fighter(1, None, False)
        else:
            self._fighter(0, self.p1, False)
            self._fighter(1, cur_idx, True)
        g.text('banner', 'VS', IW // 2, 112, 'c') if False else None
        for i in range(len(self.roster) + 1):
            x, y = self.tile_x(i), 272
            on = i == self.cur
            blue = self.phase == 1 and on
            c.blit(g.ui('tile_frame_blue' if blue else 'tile_frame'), (x, y))
            if i < len(self.roster):
                c.blit(self.heads[self.roster[i]['id']], (x + 5, y + 5))
            else:
                g.text('banner', '?', x + 31, y + 10, 'c')
        # cursors
        pulse = 1 + int(math.sin(self.t * 0.2) * 2)
        if self.phase == 1 and self.p1 is not None:
            cx = self.tile_x(self.p1) + 31
            c.blit(g.ui('cursor_p1'), (cx - 36, 272 + 31 - 36))
        cx = self.tile_x(self.cur) + 31
        cur = g.ui('cursor_p2' if self.phase == 1 else 'cursor_p1')
        if pulse:
            cur = pygame.transform.scale(cur, (72 + pulse * 2, 72 + pulse * 2))
        c.blit(cur, (cx - cur.get_width() // 2, 272 + 31 - cur.get_height() // 2))
        g.text('small_grey', 'LEFT / RIGHT choose     ENTER confirm     ESC back', IW // 2, 337, 'c')


STAGE_INFO = {
    'stage1_gallows_hollow': ('GALLOWS HOLLOW', 'A skull-moon forest where the condemned still sway.'),
    'stage2_vermilion_shrine': ('VERMILION SHRINE', 'A storm-lashed shrine guarded by many-faced idols.'),
}


class StageSelect(Scene):
    def __init__(self, app):
        super().__init__(app)
        self.bd = Backdrop(self.g)
        self.ids = sorted(p.name for p in (ASSETS / 'stages').iterdir() if p.is_dir())
        self.cur = app.sel['stage'] % (len(self.ids) + 1)
        self.thumbs = {}
        for sid in self.ids:
            im = pygame.image.load(str(ASSETS / 'stages' / sid / 'preview.png')).convert()
            self.thumbs[sid] = pygame.transform.smoothscale(im, (160, 90))

    def x_of(self, i):
        n = len(self.ids) + 1
        tot = n * 172 + (n - 1) * 14
        return (IW - tot) // 2 + i * 186

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        n = len(self.ids) + 1
        for ev in self.controls.take_nav():
            if ev == 'left':
                self.cur = (self.cur - 1) % n
                self.audio.play('ui_move')
            elif ev == 'right':
                self.cur = (self.cur + 1) % n
                self.audio.play('ui_move')
            elif ev == 'ok':
                self.audio.play('ui_ready')
                self.app.sel['stage'] = self.cur
                self.app.sel['stage_id'] = self.ids[self.cur] if self.cur < len(self.ids) else self.app.rng.choice(self.ids)
                self.next_scene = ('vs',)
            elif ev == 'back':
                self.audio.play('ui_back')
                self.next_scene = ('charselect',)

    def draw(self):
        g = self.g
        c = g.canvas
        self.bd.draw()
        g.text('title', 'SELECT STAGE', IW // 2, 20, 'c')
        for i in range(len(self.ids) + 1):
            x, y = self.x_of(i), 90
            on = i == self.cur
            c.blit(g.ui('thumb_frame_sel' if on else 'thumb_frame'), (x, y))
            if i < len(self.ids):
                th = self.thumbs[self.ids[i]]
                c.blit(th, (x + 6, y + 6))
                if not on:
                    draw_dim_rect(c, (x + 6, y + 6, 160, 90), 90)
            else:
                pygame.draw.rect(c, (20, 8, 16), (x + 6, y + 6, 160, 90))
                g.text('banner', '?', x + 86, y + 26, 'c')
        if self.cur < len(self.ids):
            name, desc = STAGE_INFO.get(self.ids[self.cur], (self.ids[self.cur], ''))
        else:
            name, desc = 'RANDOM', 'Let fate choose the battlefield.'
        g.text('banner', name, IW // 2, 214, 'c')
        g.text('ui_white', desc, IW // 2, 272, 'c')
        g.text('small_grey', 'LEFT / RIGHT choose     ENTER confirm     ESC back', IW // 2, 326, 'c')


def draw_dim_rect(c, rect, alpha):
    s = pygame.Surface(rect[2:])
    s.set_alpha(alpha)
    c.blit(s, rect[:2])


class VSScreen(Scene):
    DURATION = 170

    def __init__(self, app):
        super().__init__(app)
        from .characters import ROSTER
        self.bd = Backdrop(self.g)
        self.ch = [ROSTER[app.sel['p1']], ROSTER[app.sel['p2']]]
        self.sp = [app.sprites(c['id']) for c in self.ch]
        sid = app.sel['stage_id']
        self.stage_name = STAGE_INFO.get(sid, (sid, ''))[0]
        self.audio.play('round_start', 0.8)

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        nav = self.controls.take_nav()
        if self.t >= self.DURATION or (self.t > 30 and 'ok' in nav):
            self.next_scene = ('fight',)

    def draw(self):
        g = self.g
        c = g.canvas
        self.bd.draw()
        k = min(1.0, self.t / 24.0)
        e = 1 - (1 - k) ** 3
        lx = int(-260 + (24 + 260) * e)
        rx = int(IW + 20 - (260 + (IW - 376 - 20 + 20) * 0 + (IW + 20 - 376)) * e) if False else int(IW + 20 - (IW + 20 - 376) * e)
        c.blit(self.sp[0].portrait_full, (lx, 50))
        c.blit(g.flipped(self.sp[1].portrait_full), (rx, 50))
        s = g.fonts['vs'].render('VS')
        sc = 1.0 + max(0.0, 1 - self.t / 30.0) * 1.5
        s2 = pygame.transform.scale(s, (int(s.get_width() * sc), int(s.get_height() * sc))) if sc > 1.02 else s
        c.blit(s2, ((IW - s2.get_width()) // 2, 150 - s2.get_height() // 2))
        g.text('title', self.ch[0]['name'], 24 + 120, 296, 'c')
        g.text('title', self.ch[1]['name'] + '  (CPU)', 376 + 120, 296, 'c')
        g.text('ui_gold', self.stage_name, IW // 2, 320, 'c')


class Result(Scene):
    def __init__(self, app, winner, wins):
        super().__init__(app)
        from .characters import ROSTER
        self.bd = Backdrop(self.g)
        self.winner, self.wins = winner, wins
        self.menu = MenuList(['REMATCH', 'CHARACTER SELECT', 'STAGE SELECT', 'MAIN MENU'], 470, 150)
        self.ch = [ROSTER[app.sel['p1']], ROSTER[app.sel['p2']]]
        self.audio.play('victory' if winner == 0 else ('ui_denied' if winner == 1 else 'timeup'))

    def update(self):
        self.t += 1
        self.bd.update()
        self.controls.poll()
        s = self.menu.handle(self.controls.take_nav(), self.audio)
        if s is not None:
            self.next_scene = [('restart',), ('charselect',), ('stagesel',), ('menu',)][s]

    def draw(self):
        g = self.g
        c = g.canvas
        self.bd.draw()
        draw_dim(c, 60)
        text = 'YOU WIN' if self.winner == 0 else ('CPU WINS' if self.winner == 1 else 'DRAW GAME')
        g.text('banner', text, IW // 2, 30, 'c')
        if self.winner >= 0:
            ch = self.ch[self.winner]
            spr = self.app.sprites(ch['id'])
            n = spr.count('victory_taunt')
            fi = n - 1 - (int(self.t / 6) % 3 if self.t > 60 else 0) if self.t > 60 else min(n - 1, self.t // 5)
            surf, ox, oy = spr.frame('victory_taunt', max(0, min(n - 1, fi)), False)
            c.blit(surf, (150 + ox, 270 + oy))
            g.text('title', ch['name'], 150, 290, 'c')
        g.text('ui_white', 'ROUNDS   %d  -  %d' % tuple(self.wins), 470 - 0, 118, 'c')
        self.menu.draw(g)
