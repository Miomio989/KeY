"""
KeY - fighter state machine (movement, normals, motion-input specials, super, throw, damage states).
World space: x grows to the right, `h` is the height above the floor (>= 0), the floor line is stage.floor_y.
All timing is in 60 Hz logic ticks.
"""
from .core import NEUTRAL, TICK_MS

MAX_LIFE = 1000
STOCK = 1000
MAX_METER = 3 * STOCK

WALK_F, WALK_B, RUN_V = 1.65, 1.35, 3.1
JUMP_VY, GRAV = -8.7, 0.44
DASH_V, DASH_T = 4.4, 17
BACKDASH_V, BACKDASH_T = 3.9, 19

STAND_HURT = (-17, -152, 17, 0)
CROUCH_HURT = (-19, -98, 19, 0)
AIR_HURT = (-17, -146, 17, -14)

NEUTRAL_STATES = ('idle', 'walk', 'crouch', 'run')
FACING_STATES = ('idle', 'walk', 'crouch', 'run', 'block', 'hit', 'intro', 'win')
NO_HURT = ('knockdown', 'getup', 'ko', 'thrown', 'intro', 'win')

_DIRMAP = {(-1, -1): 1, (0, -1): 2, (1, -1): 3, (-1, 0): 4, (0, 0): 5, (1, 0): 6, (-1, 1): 7, (0, 1): 8, (1, 1): 9}
D = {1, 2, 3}
M_QCF = [({1, 2, 3}, {3, 6}, {6, 9, 3})]
M_QCF_FAST = [({1, 2, 3}, {6, 9})]
M_QCB = [({1, 2, 3}, {1, 4}, {4, 7, 1})]
M_QCB_FAST = [({1, 2, 3}, {4, 7})]
M_DP = [({6, 9}, {1, 2, 3}, {3, 6})]
M_DP_FAST = [({6, 9}, {2, 3})]
M_SUPER = [({1, 2, 3}, {3, 6}, {6, 9, 3}, {1, 2, 3}, {3, 6}, {6, 9, 3})]


def numpad(fr, facing):
    h = (1 if fr.right else 0) - (1 if fr.left else 0)
    v = (1 if fr.up else 0) - (1 if fr.down else 0)
    return _DIRMAP[(h * facing, v)]


class Fighter:
    def __init__(self, slot, ch, spr, x, facing, controller, game):
        self.slot, self.ch, self.spr, self.game = slot, ch, spr, game
        self.ctrl = controller
        self.moves = ch['moves']
        self.start_x = x
        self.wins = 0
        self.meter = 0
        self.reset_round(x, facing)

    # ---- round setup -----------------------------------------------------------------------
    def reset_round(self, x, facing):
        self.x, self.h = float(x), 0.0
        self.vx = self.vy = self.kvx = 0.0
        self.facing = facing
        self.life = MAX_LIFE
        self.state, self.st = 'intro', 0
        self.anim = None
        self.move = None
        self.mkey = ''
        self.hit_done = set()
        self.connected = False
        self.hist = [(0, 5)]
        self.cur_dir = 5
        self.buf = {}
        self.tick_n = 0
        self.flash = 0
        self.invuln = 0
        self.stun = 0
        self.combo_hits = 0
        self.combo_dmg = 0
        self.combo_timer = 0
        self.dead = False
        self.dmg_mult = 1.0
        self.air_attacked = False
        self.target = None
        self.throw_tried = False
        self.force_frame = None
        self.hurt_frame = 0
        self.air_time = 40
        self.dash_hop = 0
        self.events = []
        self.play('idle', loop=True)

    # ---- animation helpers -----------------------------------------------------------------
    def play(self, key, start=0, end=None, loop=False, speed=1.0):
        name = self.ch['anims'].get(key, key)
        n = self.spr.count(name)
        self.anim, self.a_key = name, key
        self.a_s, self.a_e = start, (n - 1 if end is None else min(end, n - 1))
        self.a_loop, self.a_speed, self.a_t = loop, speed, 0.0
        self.force_frame = None

    def ensure(self, key, **kw):
        if self.a_key != key or self.a_loop != kw.get('loop', False):
            self.play(key, **kw)

    def frame_index(self):
        if self.force_frame is not None:
            return self.force_frame
        n = self.a_e - self.a_s + 1
        dur = self.spr.ms(self.anim) / self.a_speed
        k = int(self.a_t / dur)
        k = k % n if self.a_loop else min(k, n - 1)
        return self.a_s + k

    def anim_done(self):
        n = self.a_e - self.a_s + 1
        return (not self.a_loop) and self.a_t >= n * self.spr.ms(self.anim) / self.a_speed

    def set_state(self, s):
        self.state, self.st = s, 0

    # ---- input helpers ---------------------------------------------------------------------
    def want(self, b, win=6):
        return self.tick_n - self.buf.get(b, -99) <= win

    def eat(self, *bs):
        for b in bs:
            self.buf.pop(b, None)

    def motion(self, seqs, window=22):
        now = self.tick_n
        dirs = [d for t, d in self.hist if now - t <= window]
        for seq in seqs:
            i = 0
            for d in dirs:
                if d in seq[i]:
                    i += 1
                    if i == len(seq):
                        return True
        return False

    def double_tap(self, grp):
        h = self.hist
        if len(h) < 3:
            return False
        (t2, d2), (t1, d1), (t0, d0) = h[-1], h[-2], h[-3]
        return t2 == self.tick_n and d2 in grp and d1 not in grp and d0 in grp and self.tick_n - t0 <= 16

    def guarding(self):
        return self.state in ('idle', 'walk', 'crouch', 'block') and self.h <= 0 and self.cur_dir in (1, 4, 7)

    def crouching(self):
        return self.state == 'crouch' or (self.state == 'block' and self.cur_dir in (1, 2, 3)) or \
            (self.state == 'attack' and self.mkey.startswith('cr_')) or (self.state in ('hit',) and self.hurt_crouch)

    hurt_crouch = False

    # ---- boxes -----------------------------------------------------------------------------
    def hurtbox(self):
        if self.state in NO_HURT or self.invuln > 0:
            return None
        b = AIR_HURT if self.h > 4 else (CROUCH_HURT if self.crouching() else STAND_HURT)
        return (self.x + b[0], -self.h + b[1], self.x + b[2], -self.h + b[3])

    def hitbox(self):
        """Current active attack rectangle and its window index, or None."""
        if self.state != 'attack' or self.move is None:
            return None
        idx = self.frame_index()
        for i, (a, b) in enumerate(self.move['active']):
            if a <= idx <= b:
                x0, y0, x1, y1 = self.move['box']
                if self.facing > 0:
                    return (self.x + x0, -self.h + y0, self.x + x1, -self.h + y1), i
                return (self.x - x1, -self.h + y0, self.x - x0, -self.h + y1), i
        return None

    # ---- per-tick update -------------------------------------------------------------------
    def tick(self, fr, opp, bounds):
        self.tick_n += 1
        self.st += 1
        if self.flash:
            self.flash -= 1
        if self.invuln:
            self.invuln -= 1
        if self.combo_timer:
            self.combo_timer -= 1
            if self.combo_timer == 0:
                self.combo_hits = self.combo_dmg = 0
        if self.state in FACING_STATES and self.h <= 0 and abs(opp.x - self.x) > 1.0:
            self.facing = 1 if opp.x > self.x else -1
        d = numpad(fr, self.facing)
        if d != self.cur_dir:
            self.hist.append((self.tick_n, d))
            if len(self.hist) > 30:
                del self.hist[0]
            self.cur_dir = d
        for b in fr.pressed:
            self.buf[b] = self.tick_n
        getattr(self, '_s_' + self.state)(d, opp)
        self._physics(bounds)
        self.a_t += TICK_MS

    # ---- neutral hub -----------------------------------------------------------------------
    def _s_idle(self, d, opp):
        self.vx = 0.0
        if self._try_actions(d, opp):
            return
        if d in (7, 8, 9):
            self._jump(d)
            return
        if d in (1, 2, 3):
            if self.state != 'crouch':
                self.set_state('crouch')
                self.play('crouch', 0, 5, speed=1.6)
            return
        if self.state == 'crouch':
            self.set_state('idle')
        if d == 6 and self.double_tap({6, 9, 3}):
            self.set_state('dash')
            self.play('dash_f', speed=1.7)
            self.events.append(('sfx', 'dash'))
            self.events.append(('dust', 0))
            return
        if d == 4 and self.double_tap({4, 7, 1}):
            self.set_state('backdash')
            self.dash_hop = 22 if self.ch['anims']['dash_b'] == 'jump_backwards' else 0
            self.play('dash_b', speed=1.5)
            self.invuln = 9
            self.events.append(('sfx', 'dash'))
            self.events.append(('dust', 0))
            return
        if d == 6:
            if self.state == 'run':
                self.vx = RUN_V * self.facing
                self.ensure('run', loop=True, speed=1.1)
            else:
                self.state = 'walk'
                self.vx = WALK_F * self.facing
                self.ensure('walk_f', loop=True)
        elif d == 4:
            self.state = 'walk'
            self.vx = -WALK_B * self.facing
            self.ensure('walk_b', loop=True)
        else:
            self.state = 'idle'
            self.ensure('idle', loop=True)

    _s_walk = _s_idle
    _s_crouch = _s_idle
    _s_run = _s_idle

    def _s_intro(self, d, opp):
        self.ensure('idle', loop=True)

    def _s_win(self, d, opp):
        pass

    def _s_dash(self, d, opp):
        k = self.st / DASH_T
        self.vx = DASH_V * (1.0 - 0.55 * k) * self.facing
        if self.st >= DASH_T:
            if d == 6:
                self.set_state('run')
                self.play('run', loop=True, speed=1.1)
            else:
                self.set_state('idle')
                self.play('idle', loop=True)

    def _s_backdash(self, d, opp):
        k = self.st / BACKDASH_T
        self.vx = -BACKDASH_V * (1.0 - 0.5 * k) * self.facing
        if self.dash_hop:
            import math
            self.h = self.dash_hop * math.sin(math.pi * min(k, 1.0))
        if self.st >= BACKDASH_T:
            self.h = 0.0
            self.set_state('idle')
            self.play('idle', loop=True)

    # ---- actions ---------------------------------------------------------------------------
    def _try_actions(self, d, opp):
        if self.want('super') and self.game.meter_of(self) >= STOCK:
            self.eat('super')
            self.start_move('super')
            return True
        if self.want('throw', 5) or (self.want('light', 3) and self.want('kick', 3)):
            self.eat('throw', 'light', 'kick')
            self.start_throw()
            return True
        for btn in ('heavy', 'medium', 'light'):
            if self.want(btn, 5):
                key = self._special_for(btn)
                if key:
                    self.eat(btn)
                    self.start_move(key, btn)
                    return True
                self.eat(btn)
                self.start_move(('cr_' if d in (1, 2, 3) else 'st_') + btn[0].upper(), btn)
                return True
        if self.want('kick', 5):
            self.eat('kick')
            self.start_move(('cr_' if d in (1, 2, 3) else 'st_') + 'K')
            return True
        return False

    def _special_for(self, btn):
        if btn == 'heavy' and self.game.meter_of(self) >= STOCK and self.motion(M_SUPER, 40):
            return 'super'
        if self.motion(M_QCF, 22) or self.motion(M_QCF_FAST, 9):
            return 'sp_236'
        if self.motion(M_QCB, 22) or self.motion(M_QCB_FAST, 9):
            return 'sp_214'
        if self.motion(M_DP, 22) or self.motion(M_DP_FAST, 10):
            return 'sp_623'
        return None

    def start_move(self, key, btn='light'):
        m = self.moves.get(key)
        if m is None:
            return
        self.move, self.mkey = m, key
        self.set_state('attack')
        self.hit_done = set()
        self.connected = False
        self.dmg_mult = {'light': 0.9, 'medium': 1.0, 'heavy': 1.12}.get(btn, 1.0) if m['kind'] == 'special' else 1.0
        s, e = m['frames'] or (0, self.spr.count(m['anim']) - 1)
        self.play(m['anim'], s, e, speed=m['speed'])
        if m['invuln']:
            self.invuln = m['invuln']
        if m['kind'] == 'super':
            self.game.begin_super(self)
        else:
            self.events.append(('sfx', m['swing']))
        if m['air']:
            self.air_attacked = True

    def start_throw(self):
        self.set_state('throw')
        self.target = None
        self.throw_tried = False
        self.play('throw', speed=1.15)
        self.events.append(('sfx', 'whoosh_light'))

    def _jump(self, d):
        self.vy = JUMP_VY
        self.vx = {7: -2.0, 8: 0.0, 9: 2.3}[d] * self.facing
        self.air_attacked = False
        self.set_state('jump')
        self.air_time = 2 * abs(JUMP_VY) / GRAV
        self.play({7: 'jump_b', 8: 'jump_n', 9: 'jump_f'}[d], speed=1.0)
        self.events.append(('sfx', 'jump'))
        self.events.append(('dust', 0))
        self.h = 0.01
        self.jump_start = self.tick_n

    def _s_jump(self, d, opp):
        if not self.air_attacked and self.h > 6:
            for btn, k in (('heavy', 'j_H'), ('medium', 'j_M'), ('light', 'j_L'), ('kick', 'j_K')):
                if self.want(btn, 4):
                    self.eat(btn)
                    self.start_move(k, btn)
                    return
        n = self.spr.count(self.anim)
        self.force_frame = min(n - 1, int((self.tick_n - self.jump_start) / self.air_time * n))

    def _s_attack(self, d, opp):
        m = self.move
        idx = self.frame_index()
        if m['lunge'] and self.h <= 0:
            a, b, v = m['lunge']
            self.vx = v * self.facing if a <= idx <= b else 0.0
        elif self.h <= 0:
            self.vx = 0.0
        # cancels (on contact only)
        if self.connected and m['cancel'] and m['kind'] == 'normal' and not m['air']:
            if self.want('super', 5) and self.game.meter_of(self) >= STOCK:
                self.eat('super')
                self.start_move('super')
                return
            for btn in ('heavy', 'medium', 'light'):
                if self.want(btn, 5):
                    sp = self._special_for(btn)
                    if sp:
                        self.eat(btn)
                        self.start_move(sp, btn)
                        return
                    low = self.mkey.endswith('_L')
                    mid = self.mkey.endswith('_M')
                    rank = {'light': 0, 'medium': 1, 'heavy': 2}[btn]
                    if (low and rank >= 1) or (mid and rank == 2):
                        self.eat(btn)
                        self.start_move(('cr_' if d in (1, 2, 3) else 'st_') + btn[0].upper(), btn)
                        return
        if self.anim_done():
            self.move = None
            if self.h > 0:
                self.set_state('jump')
                self.air_attacked = True
                self.play('jump_n', 0, speed=1.0)
                self.force_frame = 7
            elif d in (1, 2, 3):
                self.set_state('crouch')
                self.play('crouch', 5, 5)
            else:
                self.set_state('idle')
                self.play('idle', loop=True)
            self.vx = 0.0

    def _s_throw(self, d, opp):
        self.vx = 0.0
        idx = self.frame_index()
        if idx >= 2 and not self.throw_tried:
            self.throw_tried = True
            if abs(opp.x - self.x) < 64 and opp.can_be_thrown() and self.h <= 0:
                self.target = opp
                opp.begin_thrown(self)
                self.events.append(('sfx', 'grab'))
        if idx >= 5 and self.target is not None and self.target.state == 'thrown':
            self.connected = True
            self.game.throw_connect(self, self.target)
            self.target = None
        if self.anim_done():
            self.set_state('idle')
            self.play('idle', loop=True)

    # ---- being hit -------------------------------------------------------------------------
    def can_be_thrown(self):
        return self.state in ('idle', 'walk', 'crouch', 'run', 'block', 'dash', 'backdash', 'hit') and self.h <= 0 and self.invuln == 0

    def begin_thrown(self, att):
        self.set_state('thrown')
        self.move = None
        self.vx = 0.0
        self.play('hurt', 2, 3, speed=1.0)

    def _s_thrown(self, d, opp):
        att = opp
        if att.state != 'throw' and att.target is not self:
            self.state, self.st = 'idle', 0
            return
        self.x = att.x + att.facing * 30
        self.facing = -att.facing

    def hit_react(self, att, m, dmg, knock, hit_crouch=False):
        self.move = None
        self.flash = 3
        self.vx = 0.0
        dirn = 1 if self.x >= att.x else -1
        if knock or self.h > 0 or self.dead:
            self.set_state('air_hurt')
            self.vy = -6.2 if self.h <= 0 else -4.2
            self.h = max(self.h, 0.5)
            self.vx = dirn * (2.1 if not self.dead else 2.6)
            self.kvx = 0.0
            self.play('hurt', 3, 5, speed=1.0)
            self.force_frame = None
            self.air_time = 2 * abs(self.vy) / GRAV
        else:
            self.set_state('hit')
            self.stun = m['stun']
            self.hurt_crouch = hit_crouch
            self.kvx = dirn * m['pb']
            f0 = 0 if dmg < 45 else 2
            self.hurt_frame = f0 + (self.game.rng.random() < 0.5)
            self.play('hurt', self.hurt_frame, self.hurt_frame)

    def block_react(self, att, m):
        crouch = self.cur_dir in (1, 2, 3)
        self.set_state('block')
        self.stun = m['bstun']
        self.kvx = (1 if self.x >= att.x else -1) * m['pbb']
        self.vx = 0.0
        if crouch:
            self.play('crouch', 5, 5)
        else:
            self.play('block', 1, 5, speed=2.4)

    def _s_hit(self, d, opp):
        self.stun -= 1
        if self.stun <= 0:
            self.hurt_crouch = False
            self.set_state('idle')
            self.play('idle', loop=True)

    def _s_block(self, d, opp):
        self.stun -= 1
        if self.stun <= 0:
            self.set_state('crouch' if d in (1, 2, 3) else 'idle')
            if self.state == 'crouch':
                self.play('crouch', 5, 5)
            else:
                self.play('idle', loop=True)

    def _s_air_hurt(self, d, opp):
        n = 3
        self.force_frame = 3 + min(2, int(self.st / max(1.0, self.air_time) * n))

    def _s_knockdown(self, d, opp):
        if self.st > 34:
            self.set_state('getup')
            self.play('hurt', 9, 9)
            self.invuln = 14

    def _s_getup(self, d, opp):
        if self.st > 12:
            self.set_state('idle')
            self.play('idle', loop=True)
            self.invuln = 4

    def _s_ko(self, d, opp):
        pass

    def _land_down(self):
        self.vx = 0.0
        self.set_state('ko' if self.dead else 'knockdown')
        self.play('hurt', 6, 8, speed=1.3)
        self.events.append(('sfx', 'knockdown'))
        self.events.append(('dust', 1))

    # ---- physics ---------------------------------------------------------------------------
    def _physics(self, bounds):
        self.x += self.vx + self.kvx
        self.kvx *= 0.86
        if abs(self.kvx) < 0.04:
            self.kvx = 0.0
        airborne_state = self.state in ('jump', 'air_hurt') or (self.state == 'attack' and self.move and self.move['air'])
        if airborne_state or self.h > 0 and self.state not in ('backdash',):
            self.vy += GRAV
            self.h -= self.vy
            if self.h <= 0 and self.vy > 0:
                self.h = 0.0
                self.vy = 0.0
                if self.state == 'air_hurt':
                    self._land_down()
                else:
                    if self.state == 'attack':
                        self.move = None
                    self.vx = 0.0
                    self.set_state('idle')
                    self.play('idle', loop=True)
                    self.events.append(('sfx', 'land'))
                    self.events.append(('dust', 0))
        lo, hi = bounds
        if self.x < lo:
            self.x = lo
        elif self.x > hi:
            self.x = hi

    # ---- drawing ---------------------------------------------------------------------------
    def draw(self, canvas, cam_x, floor_y):
        surf, ox, oy = self.spr.frame(self.anim, self.frame_index(), self.facing < 0, self.flash > 0)
        canvas.blit(surf, (int(self.x - cam_x) + ox, int(floor_y - self.h) + oy))
