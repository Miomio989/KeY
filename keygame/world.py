"""
KeY - stage renderer (parallax layers + animated overlays), particle FX and the fight HUD.
"""
import json
import math

import pygame

from .core import ASSETS, IW, IH, UI


# ----------------------------------------------------------------------------------------------
# stage
# ----------------------------------------------------------------------------------------------
class Stage:
    def __init__(self, sid):
        d = ASSETS / 'stages' / sid
        meta = json.loads((d / 'stage.json').read_text())
        self.id, self.name, self.floor_y = sid, meta['name'], meta['floor_y']
        self.layers = {}
        self.bg = self.fg = None
        for ly in meta['layers']:
            if ly['kind'] == 'background':
                s = pygame.image.load(str(d / ly['file'])).convert()
            else:
                s = pygame.image.load(str(d / ly['file'])).convert_alpha()
            L = {'key': ly['key'], 'surf': s, 'w': s.get_width()}
            self.layers[ly['key']] = L
            if ly['kind'] == 'background':
                self.bg = L
            else:
                self.fg = L
        self.width = self.fg['w']
        self.cam_max = self.width - IW
        self.anims = []
        for a in meta['anims']:
            sheet = pygame.image.load(str(d / a['file'])).convert_alpha()
            cw, ch = a['cw'], a['ch']
            frames = []
            for i in range(a['frames']):
                col, row = i % a['cols'], i // a['cols']
                frames.append(sheet.subsurface((col * cw, row * ch, cw, ch)))
            e = dict(a)
            e['frames_s'] = frames
            e['sheet'] = sheet
            self.anims.append(e)
        self.t = 0

    def scroll(self, layer, cam):
        return int(cam * (layer['w'] - IW) / max(1, self.fg['w'] - IW))

    def update(self):
        self.t += 1

    def _draw_anims(self, canvas, key, cam):
        L = self.layers[key]
        sx = self.scroll(L, cam)
        for a in self.anims:
            if a['layer'] != key:
                continue
            fps = a['fps']
            if 'strips' in a:
                for i, st in enumerate(a['strips']):
                    period = 190 + 83 * i
                    ph = (self.t + 47 * i * 3) % period
                    n = len(a['frames_s'])
                    cw, ch = a['cw'], a['ch']
                    seq_len = int(n * 60 / fps) + 2
                    if ph < seq_len:
                        fi = min(n - 1, int(ph * fps / 60))
                        sheet = a['sheet']
                        canvas.blit(sheet, (st['x'] - sx, st['y']), (fi * cw, st['row'] * ch, cw, ch))
            else:
                fi = int(self.t * fps / 60) % len(a['frames_s'])
                canvas.blit(a['frames_s'][fi], (a['x'] - sx, a['y']))

    def draw(self, canvas, cam):
        cam = max(0, min(self.cam_max, int(cam)))
        canvas.blit(self.bg['surf'], (-self.scroll(self.bg, cam), 0))
        self._draw_anims(canvas, self.bg['key'], cam)
        canvas.blit(self.fg['surf'], (-cam, 0))
        self._draw_anims(canvas, self.fg['key'], cam)


# ----------------------------------------------------------------------------------------------
# FX
# ----------------------------------------------------------------------------------------------
class FX:
    def __init__(self, gfx):
        self.items = []
        self.kinds = {}
        for name, fw, fh, tpf in (('fx_hit', 64, 64, 3), ('fx_block', 64, 64, 3), ('fx_dust', 40, 26, 3)):
            sheet = gfx.ui(name)
            n = sheet.get_width() // fw
            self.kinds[name] = ([sheet.subsurface((i * fw, 0, fw, fh)) for i in range(n)], fw, fh, tpf)
        self.kinds['fx_hit_big'] = ([pygame.transform.scale(f, (96, 96)) for f in self.kinds['fx_hit'][0]], 96, 96, 3)
        self.shadow = gfx.ui('shadow')
        self._sh = {}

    def spawn(self, kind, x, y, flip=False):
        """x in world px, y relative to the floor line (negative = up)."""
        self.items.append([kind, x, y, 0, flip])

    def update(self):
        keep = []
        for it in self.items:
            it[3] += 1
            frames, fw, fh, tpf = self.kinds[it[0]]
            if it[3] < len(frames) * tpf:
                keep.append(it)
        self.items = keep

    def draw(self, canvas, cam, floor_y):
        for kind, x, y, t, flip in self.items:
            frames, fw, fh, tpf = self.kinds[kind]
            f = frames[min(len(frames) - 1, t // tpf)]
            if flip:
                f = pygame.transform.flip(f, True, False)
            canvas.blit(f, (int(x - cam - fw / 2), int(floor_y + y - fh / 2)))

    def draw_shadow(self, canvas, fighter, cam, floor_y):
        k = max(0.35, 1.0 - fighter.h / 220.0)
        w = int(76 * k) // 4 * 4
        s = self._sh.get(w)
        if s is None:
            s = self._sh[w] = pygame.transform.scale(self.shadow, (w, max(4, int(w * 0.2))))
        canvas.blit(s, (int(fighter.x - cam - w / 2), floor_y - s.get_height() // 2 + 2))


# ----------------------------------------------------------------------------------------------
# HUD
# ----------------------------------------------------------------------------------------------
class Hud:
    def __init__(self, gfx, chars, names):
        self.g = gfx
        lay = gfx.layout
        self.bw, self.bh = lay['bar']['size']
        self.wx, self.wy, self.ww, self.wh = lay['bar']['win']
        self.mw, self.mh = lay['meter']['size']
        self.mwx, self.mwy, self.mww, self.mwh = lay['meter']['win']
        u = gfx.ui
        self.frame = [u('hud_bar_frame'), gfx.flipped(u('hud_bar_frame'))]
        self.back, self.hp, self.low, self.trail = u('hud_bar_back'), u('hud_fill_hp'), u('hud_fill_low'), u('hud_fill_trail')
        self.mframe = [u('hud_meter_frame'), gfx.flipped(u('hud_meter_frame'))]
        self.mback, self.mfill, self.mmax = u('hud_meter_back'), u('hud_meter_fill'), u('hud_meter_max')
        self.portrait = [u('hud_portrait_' + c['id']) for c in chars]
        self.timer_plaque = u('hud_timer')
        self.pip = [u('hud_pip_empty'), u('hud_pip_full')]
        self.name = [u('hud_name_p1'), u('hud_name_p2')]
        self.names = names
        self.trail_v = [1.0, 1.0]
        self.hold = [0, 0]
        self.last = [1.0, 1.0]
        self.t = 0

    def reset(self):
        self.trail_v = [1.0, 1.0]
        self.last = [1.0, 1.0]
        self.hold = [0, 0]

    def update(self, fighters):
        self.t += 1
        for i, f in enumerate(fighters):
            v = f.life / 1000.0
            if v < self.last[i] - 1e-4:
                self.hold[i] = 26
            self.last[i] = v
            if v > self.trail_v[i]:
                self.trail_v[i] = v
            elif self.hold[i] > 0:
                self.hold[i] -= 1
            else:
                self.trail_v[i] = max(v, self.trail_v[i] - 0.012)

    @staticmethod
    def _fill(canvas, tex, x, y, w, h, frac, right):
        fw = int(round(w * max(0.0, min(1.0, frac))))
        if fw <= 0:
            return
        if right:
            canvas.blit(tex, (x + w - fw, y), (w - fw, 0, fw, h))
        else:
            canvas.blit(tex, (x, y), (0, 0, fw, h))

    def draw(self, canvas, fighters, timer, wins, round_no, show_timer=True):
        g = self.g
        for i, f in enumerate(fighters):
            p1 = i == 0
            fx = 40 if p1 else IW - 40 - self.bw
            fy = 8
            wx = fx + (self.wx if p1 else self.bw - self.wx - self.ww)
            wy = fy + self.wy
            canvas.blit(self.back, (wx, wy))
            v = f.life / 1000.0
            self._fill(canvas, self.trail, wx, wy, self.ww, self.wh, self.trail_v[i], p1)
            tex = self.low if (v < 0.25 and (self.t // 6) % 2 == 0) else self.hp
            self._fill(canvas, tex, wx, wy, self.ww, self.wh, v, p1)
            canvas.blit(self.frame[0 if p1 else 1], (fx, fy))
            px = 3 if p1 else IW - 3 - 46
            canvas.blit(self.portrait[i], (px, 2))
            # name plate + round pips
            nx = 46 if p1 else IW - 46 - 132
            canvas.blit(self.name[0] if p1 else g.flipped(self.name[1]), (nx, 34))
            if p1:
                g.text('ui_white', self.names[i], nx + 7, 36)
            else:
                g.text('ui_white', self.names[i], nx + 125, 36, 'r')
            for k in range(2):
                ex = (48 + k * 18) if p1 else (IW - 48 - 16 - k * 18)
                canvas.blit(self.pip[1 if k < wins[i] else 0], (ex, 51))
            # super meter
            mx = 10 if p1 else IW - 10 - self.mw
            my = IH - self.mh - 6
            mwx = mx + (self.mwx if p1 else self.mw - self.mwx - self.mww)
            mwy = my + self.mwy
            canvas.blit(self.mback, (mwx, mwy))
            frac = f.meter / 3000.0
            full = f.meter >= 3000
            tex = self.mmax if (full and (self.t // 5) % 2 == 0) else (self.mmax if f.meter >= 3000 else self.mfill)
            self._fill(canvas, tex, mwx, mwy, self.mww, self.mwh, frac, not p1)
            canvas.blit(self.mframe[0 if p1 else 1], (mx, my))
            lv = int(f.meter // 1000)
            lab = 'MAX' if full else ('LV %d' % lv)
            font = 'small_gold' if lv else 'small_cyan'
            if p1:
                g.text(font, 'SUPER ' + lab, mx + 14, my - 9)
            else:
                g.text(font, 'SUPER ' + lab, mx + self.mw - 14, my - 9, 'r')
        # timer
        canvas.blit(self.timer_plaque, ((IW - 50) // 2, 3))
        if show_timer:
            g.text('timer', '%02d' % max(0, timer), IW // 2, 17, 'c')
        # combo counters (number is drawn at 2x, nearest neighbour, like the rest of the framebuffer)
        for i, f in enumerate(fighters):
            if f.combo_hits >= 2:
                p1 = i == 0
                num = g.fonts['combo'].render(str(f.combo_hits))
                num = pygame.transform.scale(num, (num.get_width() * 2, num.get_height() * 2))
                pop = max(0, f.combo_timer - 68)
                x = 14 if p1 else IW - 14 - num.get_width()
                canvas.blit(num, (x - pop, 88))
                nw = g.tw('combo', str(f.combo_hits)) * 2
                lx = x + nw + 4 if p1 else x - 4
                g.text('banner' if False else 'ui_gold', 'HITS', lx if p1 else lx, 112, 'l' if p1 else 'r')
                g.text('small_white', '%d DAMAGE' % f.combo_dmg, 16 if p1 else IW - 16, 142, 'l' if p1 else 'r')
