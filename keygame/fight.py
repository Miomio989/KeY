"""
KeY - the fight scene: round flow, hit resolution, camera, HUD, pause, plus the (placeholder) CPU controller.
"""
import math
import random

import pygame

from .core import IW, IH, NEUTRAL, Frame
from .fighter import Fighter, MAX_LIFE, MAX_METER, STOCK
from .menus import MenuList, draw_controls_panel, draw_dim
from .world import FX, Hud, Stage

ROUND_TIME = 99
WIN_ROUNDS = 2


class CPUController:
    """Placeholder opponent: no AI yet, it only stands in its fighting stance (training-dummy behaviour).
    The interface (think(me, opp, game) -> Frame) is what the real AI will implement later."""

    def think(self, me, opp, game):
        return NEUTRAL


def overlap(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class Fight:
    def __init__(self, app, cids, stage_id):
        self.app = app
        self.gfx, self.audio, self.controls = app.gfx, app.audio, app.controls
        self.rng = random.Random()
        self.stage = Stage(stage_id)
        from .characters import BY_ID
        self.chars = [BY_ID[c] for c in cids]
        ctrls = [None, CPUController()]
        self.f = []
        for i, ch in enumerate(self.chars):
            self.f.append(Fighter(i, ch, app.sprites(ch['id']), 0, 1 if i == 0 else -1, ctrls[i], self))
        self.fx = FX(self.gfx)
        self.hud = Hud(self.gfx, self.chars, [self.chars[0]['name'], self.chars[1]['name'] + ' (CPU)'])
        self.vig = self.gfx.ui('vignette')
        self.round_no = 1
        self.cam = 0.0
        self.shake = 0.0
        self.paused = None
        self.show_controls = False
        self.debug = False
        self.next_scene = None
        self.start_round()

    # ---- game services used by fighters ------------------------------------------------------
    def meter_of(self, f):
        return f.meter

    def begin_super(self, f):
        f.meter = max(0, f.meter - STOCK)
        self.superflash = 40
        self.super_user = f
        self.audio.play('super_flash')
        f.events.clear()

    def throw_connect(self, att, tgt):
        scale = max(0.4, 1 - 0.1 * att.combo_hits)
        dmg = int(110 * scale)
        tgt.life = max(0, tgt.life - dmg)
        tgt.dead = tgt.life <= 0
        tgt.hit_react(att, None, dmg, True)
        att.combo_hits, att.combo_dmg, att.combo_timer = 1, dmg, 70
        att.meter = min(MAX_METER, att.meter + 150)
        tgt.meter = min(MAX_METER, tgt.meter + 100)
        self.fx.spawn('fx_hit_big', tgt.x, -70)
        self.audio.play('throw')
        self.hitstop = 9
        self.shake = 5

    # ---- round flow ---------------------------------------------------------------------------
    def start_round(self):
        a, b = self.f
        a.reset_round(self.stage.width / 2 - 70, 1)
        b.reset_round(self.stage.width / 2 + 70, -1)
        self.hud.reset()
        self.fx.items.clear()
        self.phase = 'intro'
        self.pt = 0
        self.timer = ROUND_TIME * 60
        self.hitstop = 0
        self.superflash = 0
        self.super_user = None
        self.banner = None
        self.winner = None
        self.cam = max(0, min(self.stage.cam_max, self.stage.width / 2 - IW / 2))
        self.audio.play('round_start')

    def set_banner(self, text, ticks, font='banner'):
        self.banner = [text, 0, ticks, font]

    def update_cam(self, snap=False):
        mid = (self.f[0].x + self.f[1].x) / 2
        tgt = max(0, min(self.stage.cam_max, mid - IW / 2))
        self.cam = tgt if snap else self.cam + (tgt - self.cam) * 0.18

    def bounds(self):
        c = int(self.cam)
        return c + 22, c + IW - 22

    # ---- main update --------------------------------------------------------------------------
    def update(self):
        nav = self.controls.take_nav()
        if self.paused is not None:
            self.controls.poll()
            self._update_pause(nav)
            return
        if 'pause' in nav and self.phase in ('fight', 'intro'):
            self.paused = MenuList(['RESUME', 'CONTROLS', 'RESTART MATCH', 'CHARACTER SELECT', 'QUIT TO MENU'], IW // 2, 120)
            self.show_controls = False
            self.audio.play('ui_select')
            return
        fr = self.controls.poll()
        self.stage.update()
        self.fx.update()
        self.shake *= 0.8
        if self.banner:
            self.banner[1] += 1
            if self.banner[1] >= self.banner[2]:
                self.banner = None
        # super flash freeze
        if self.superflash > 0:
            self.superflash -= 1
            self.hud.update(self.f)
            return
        if self.hitstop > 0:
            self.hitstop -= 1
            self.hud.update(self.f)
            return
        self.pt += 1
        ph = self.phase
        if ph == 'intro':
            if self.pt == 70:
                self.set_banner('FIGHT!', 50)
                self.audio.play('fight')
            if self.pt >= 70:
                self._enter_fight()
        slow = ph in ('ko',) and self.pt < 100
        if slow and self.pt % 2:
            return
        self._step_fighters(fr if ph == 'fight' else NEUTRAL)
        self.hud.update(self.f)
        if ph == 'fight':
            self.timer -= 1
            if self.timer <= 0:
                self._time_up()
            else:
                self._check_ko()
        elif ph == 'ko':
            if self.pt == 100:
                self._award_round()
        elif ph == 'timeup':
            if self.pt == 90:
                self._award_round()
        elif ph == 'win':
            if self.pt >= 190:
                self._next_round()

    def _enter_fight(self):
        if self.phase == 'intro':
            self.phase, self.pt = 'fight', 0
            for f in self.f:
                f.set_state('idle')
                f.play('idle', loop=True)

    def _step_fighters(self, fr):
        a, b = self.f
        self.update_cam()
        bnd = self.bounds()
        for f, o in ((a, b), (b, a)):
            frame = fr if f.slot == 0 else (f.ctrl.think(f, o, self) if self.phase == 'fight' else NEUTRAL)
            f.tick(frame, o, bnd)
            for kind, v in f.events:
                if kind == 'sfx':
                    self.audio.play(v, 0.9)
                elif kind == 'dust':
                    self.fx.spawn('fx_dust', f.x - f.facing * 6, -2 if v == 0 else -4)
            f.events.clear()
        if self.superflash > 0:  # a super was just triggered; hold the world this tick
            return
        # push boxes
        if a.h < 45 and b.h < 45 and a.state != 'thrown' and b.state != 'thrown':
            dx = b.x - a.x
            if abs(dx) < 36:
                sgn = 1 if dx > 0 else (1 if a.facing > 0 else -1)
                push = (36 - abs(dx)) / 2
                a.x -= sgn * push
                b.x += sgn * push
                lo, hi = bnd
                for f, o in ((a, b), (b, a)):
                    if f.x < lo:
                        o.x += lo - f.x
                        f.x = lo
                    elif f.x > hi:
                        o.x -= f.x - hi
                        f.x = hi
        self._resolve_hits(bnd)
        self.update_cam(snap=False)

    # ---- hits ---------------------------------------------------------------------------------
    def can_block(self, d, m):
        if d.state not in ('idle', 'walk', 'crouch', 'block') or d.h > 0 or d.invuln > 0:
            return False
        c = d.cur_dir
        if m['height'] == 'low':
            return c == 1
        if m['height'] == 'high':
            return c in (4, 7)
        return c in (1, 4, 7)

    def _resolve_hits(self, bnd):
        todo = []
        for att, dfn in ((self.f[0], self.f[1]), (self.f[1], self.f[0])):
            hb = att.hitbox()
            if hb is None:
                continue
            box, wi = hb
            if wi in att.hit_done:
                continue
            hurt = dfn.hurtbox()
            if hurt is not None and overlap(box, hurt):
                todo.append((att, dfn, box, wi, hurt))
        for att, dfn, box, wi, hurt in todo:
            self._apply_hit(att, dfn, box, wi, hurt, bnd)

    def _apply_hit(self, att, dfn, box, wi, hurt, bnd):
        m = att.move
        att.hit_done.add(wi)
        cx = (max(box[0], hurt[0]) + min(box[2], hurt[2])) / 2
        cy = (max(box[1], hurt[1]) + min(box[3], hurt[3])) / 2
        at_wall = dfn.x <= bnd[0] + 3 or dfn.x >= bnd[1] - 3
        att.connected = True
        if self.can_block(dfn, m):
            dfn.block_react(att, m)
            if m['kind'] != 'normal':
                dfn.life = max(1, dfn.life - max(1, int(m['dmg'] * 0.12)))
            att.meter = min(MAX_METER, att.meter + m['meter'] * 0.4)
            dfn.meter = min(MAX_METER, dfn.meter + m['meter'] * 0.3)
            self.fx.spawn('fx_block', cx, cy, flip=att.facing < 0)
            self.audio.play('block')
            self.hitstop = max(3, m['hs'] - 2)
            if at_wall:
                att.kvx = -att.facing * m['pbb'] * 1.1
            return
        in_combo = dfn.state in ('hit', 'air_hurt')
        att.combo_hits = att.combo_hits + 1 if in_combo else 1
        scale = max(0.35, 1.0 - 0.1 * (att.combo_hits - 1))
        counter = dfn.state == 'attack' and dfn.move is not None and dfn.move['kind'] == 'normal'
        dmg = max(1, int(m['dmg'] * att.dmg_mult * scale * (1.12 if counter else 1.0)))
        crouched = dfn.crouching()
        dfn.life = max(0, dfn.life - dmg)
        dfn.dead = dfn.life <= 0
        last = wi == len(m['active']) - 1
        knock = m['kd'] or dfn.h > 0 or dfn.dead or (len(m['active']) > 1 and last)
        dfn.hit_react(att, m, dmg, knock, crouched)
        att.combo_dmg += dmg
        att.combo_timer = 75
        att.meter = min(MAX_METER, att.meter + m['meter'])
        dfn.meter = min(MAX_METER, dfn.meter + m['meter'] * 0.6)
        big = m['kind'] != 'normal' or dmg >= 60
        self.fx.spawn('fx_hit_big' if big else 'fx_hit', cx, cy, flip=att.facing < 0)
        self.audio.play('super_hit' if m['kind'] == 'super' and last else m['hit'])
        self.hitstop = m['hs'] + (8 if dfn.dead else 0)
        self.shake = max(self.shake, min(7.0, dmg / 14.0))
        if at_wall:
            att.kvx = -att.facing * (m['pb'] * 1.3 + 0.4)

    # ---- round results ------------------------------------------------------------------------
    def _check_ko(self):
        a, b = self.f
        if a.dead or b.dead:
            self.phase, self.pt = 'ko', 0
            self.set_banner('K.O.', 100)
            self.audio.play('ko')
            self.shake = 8

    def _time_up(self):
        self.phase, self.pt = 'timeup', 0
        self.timer = 0
        self.set_banner('TIME UP', 90)
        self.audio.play('timeup')

    def _award_round(self):
        a, b = self.f
        if a.life > b.life:
            self.winner = 0
        elif b.life > a.life:
            self.winner = 1
        else:
            self.winner = -1
        for i, f in enumerate(self.f):
            if self.winner in (i, -1):
                f.wins += 1
        self.phase, self.pt = 'win', 0
        for i, f in enumerate(self.f):
            if self.winner == i:
                f.set_state('win')
                f.play('victory', speed=1.0)
        if self.winner >= 0:
            w = self.f[self.winner]
            self.set_banner('PERFECT' if w.life >= MAX_LIFE else 'ROUND %d WIN' % self.round_no, 150)
            self.audio.play('perfect' if w.life >= MAX_LIFE else 'victory')
        else:
            self.set_banner('DRAW', 150)

    def _next_round(self):
        a, b = self.f
        if a.wins >= WIN_ROUNDS or b.wins >= WIN_ROUNDS:
            w = -1 if (a.wins == b.wins) else (0 if a.wins > b.wins else 1)
            self.next_scene = ('result', w, [a.wins, b.wins])
            return
        self.round_no += 1
        self.start_round()

    # ---- pause --------------------------------------------------------------------------------
    def _update_pause(self, nav):
        if self.show_controls:
            if any(n in nav for n in ('ok', 'back', 'pause')):
                self.show_controls = False
                self.audio.play('ui_back')
            return
        if 'pause' in nav and 'ok' not in nav or 'back' in nav:
            self.paused = None
            self.audio.play('ui_back')
            return
        sel = self.paused.handle(nav, self.audio)
        if sel is None:
            return
        if sel == 0:
            self.paused = None
        elif sel == 1:
            self.show_controls = True
        elif sel == 2:
            self.paused = None
            self.next_scene = ('restart',)
        elif sel == 3:
            self.next_scene = ('charselect',)
        else:
            self.next_scene = ('menu',)

    # ---- drawing ------------------------------------------------------------------------------
    def draw(self):
        g = self.gfx
        c = g.canvas
        sh = int(self.shake)
        cam = self.cam + (self.rng.randint(-sh, sh) if sh else 0)
        icam = int(round(cam))
        floor = self.stage.floor_y
        self.stage.draw(c, icam)
        for f in self.f:
            self.fx.draw_shadow(c, f, icam, floor)
        order = sorted(self.f, key=lambda f: (f.state in ('attack', 'throw'), f.state not in ('ko', 'knockdown'), f.slot))
        for f in order:
            f.draw(c, icam, floor)
        self.fx.draw(c, icam, floor)
        c.blit(self.vig, (0, 0))
        if self.debug:
            self._draw_debug(c, icam, floor)
        self.hud.draw(c, self.f, int(math.ceil(self.timer / 60)), [self.f[0].wins, self.f[1].wins], self.round_no,
                      self.phase != 'intro' or self.pt > 0)
        if self.banner:
            self._draw_banner(c)
        if self.superflash > 0:
            self._draw_superflash(c, icam, floor)
        if self.paused is not None:
            draw_dim(c, 150)
            if self.show_controls:
                draw_controls_panel(g)
            else:
                g.text('banner', 'PAUSED', IW // 2, 36, 'c')
                self.paused.draw(g)

    def _draw_banner(self, c):
        text, t, total, font = self.banner
        s = self.gfx.fonts[font].render(text)
        k = 1.0 + max(0, 8 - t) * 0.09
        if t > total - 10:
            k = 1.0
        w, h = s.get_size()
        if abs(k - 1.0) > 0.01:
            s = pygame.transform.scale(s, (int(w * k), int(h * k)))
        c.blit(s, ((IW - s.get_width()) // 2, 120 - s.get_height() // 2))

    def _draw_superflash(self, c, cam, floor):
        draw_dim(c, 170)
        u = self.super_user
        t = 40 - self.superflash
        rng = random.Random(t // 2)
        for _ in range(26):
            y = rng.randint(0, IH)
            x = rng.randint(0, IW)
            ln = rng.randint(60, 220)
            col = (255, 230, 170) if rng.random() < 0.5 else (255, 120, 90)
            pygame.draw.line(c, col, (x, y), (x - ln, y + 3), 1)
        # re-draw the super user on top of the dim layer
        u.draw(c, cam, floor)
        name = u.move['name'].upper()
        slide = max(0, 14 - t) * 14
        self.gfx.text('banner', name, IW // 2 + slide, 40, 'c')

    def _draw_debug(self, c, cam, floor):
        for f in self.f:
            h = f.hurtbox()
            if h:
                pygame.draw.rect(c, (60, 255, 90), (h[0] - cam, floor + h[1], h[2] - h[0], h[3] - h[1]), 1)
            hb = f.hitbox()
            if hb:
                b = hb[0]
                pygame.draw.rect(c, (255, 60, 60), (b[0] - cam, floor + b[1], b[2] - b[0], b[3] - b[1]), 1)
            self.gfx.text('small_white', '%s %s' % (f.state, f.mkey), int(f.x - cam), floor + 6, 'c')
