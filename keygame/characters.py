"""
KeY - roster data: animation mapping + move tables for the two playable fighters, and the sprite loader.

Hit boxes are given in internal pixels relative to the fighter's feet, +x = in front of the fighter,
-y = up.  Frame numbers refer to the frames of the rendered animation (see assets/.../atlas.json).
"""
import json

import pygame

from .core import ASSETS


class SpriteSet:
    """Atlas-backed sprite frames; mirrored frames are created lazily and cached."""

    def __init__(self, cid):
        d = ASSETS / 'characters' / cid
        meta = json.loads((d / 'atlas.json').read_text())
        self.meta = meta
        self.anims = meta['anims']
        self.atlases = [pygame.image.load(str(d / f)).convert_alpha() for f in meta['atlases']]
        self.portrait_full = pygame.image.load(str(d / 'portrait_full.png')).convert_alpha()
        self.portrait_head = pygame.image.load(str(d / 'portrait_head.png')).convert_alpha()
        self._cache = {}
        self._flash = {}

    def count(self, anim):
        return len(self.anims[anim]['frames'])

    def ms(self, anim):
        return self.anims[anim]['ms']

    def frame(self, anim, idx, flip=False, flash=False):
        key = (anim, idx, flip, flash)
        r = self._cache.get(key)
        if r is None:
            f = self.anims[anim]['frames'][idx]
            ai, x, y, w, h, ox, oy = f
            surf = self.atlases[ai].subsurface((x, y, max(w, 1), max(h, 1)))
            if flash:
                surf = surf.copy()
                surf.fill((70, 60, 50, 0), special_flags=pygame.BLEND_RGB_ADD)
            if flip:
                surf = pygame.transform.flip(surf, True, False)
                ox = -(ox + w)
            r = self._cache[key] = (surf, ox, oy)
        return r


def mv(**kw):
    m = dict(anim='', frames=None, speed=1.0, active=[], box=(0, 0, 0, 0), dmg=30, stun=15, bstun=9, hs=7,
             pb=1.2, pbb=1.4, kd=False, height='mid', swing='whoosh_light', hit='hit_light', cancel=True,
             air=False, lunge=None, invuln=0, meter=90, kind='normal', launch=None, name='')
    m.update(kw)
    return m


HANZO = {
    'id': 'char1_hanzo',
    'name': 'HANZO HATTORI',
    'title': 'Shinobi Shadow-Blade',
    'bio': ['Weapon: reverse-grip katana', 'Style: ambush ninjutsu', 'Specials: Shizune Shuriken, Baku\'en Ryuu'],
    'anims': {'idle': 'fighting_stance', 'walk_f': 'walking_forwards', 'walk_b': 'walking_backwards', 'run': 'running',
              'crouch': 'crouching_ducking', 'jump_n': 'jump_neutral', 'jump_f': 'jump_forwards',
              'jump_b': 'jump_backwards', 'dash_f': 'forward_roll', 'dash_b': 'backdash_roll',
              'hurt': 'hitstun_knockdown_ko', 'block': 'block_clash', 'victory': 'victory_taunt',
              'select': 'selection', 'turn': 'turning_around', 'throw': 'grab_throw'},
    'moves': {
        'st_L': mv(anim='light_slash_standing', speed=1.35, active=[(2, 4)], box=(8, -112, 80, -52), dmg=30, name='Light Slash'),
        'cr_L': mv(anim='light_slash_crouching', speed=1.35, active=[(2, 4)], box=(8, -62, 86, -8), dmg=28, name='Crouching Light'),
        'j_L': mv(anim='light_slash_jumping', speed=1.2, active=[(2, 5)], box=(0, -112, 72, -22), dmg=34, height='high', air=True, name='Jumping Light'),
        'st_M': mv(anim='medium_slash_standing', speed=1.3, active=[(3, 6)], box=(8, -118, 98, -40), dmg=55, stun=20, bstun=13, hs=9, pb=2.0,
                   swing='whoosh_med', hit='hit_medium', meter=120, name='Medium Slash'),
        'cr_M': mv(anim='light_slash_crouching', speed=1.0, active=[(2, 5)], box=(8, -72, 104, -6), dmg=50, stun=19, bstun=12, hs=9, pb=2.0,
                   swing='whoosh_med', hit='hit_medium', meter=120, name='Crouching Medium'),
        'j_M': mv(anim='light_slash_jumping', speed=1.0, active=[(2, 5)], box=(0, -118, 84, -10), dmg=55, stun=20, bstun=13, hs=9, height='high',
                  swing='whoosh_med', hit='hit_medium', air=True, meter=120, name='Jumping Medium'),
        'st_H': mv(anim='hard_slash_standing', speed=1.2, active=[(3, 7)], box=(5, -152, 128, -15), dmg=90, stun=26, bstun=18, hs=12, pb=2.6, kd=True,
                   swing='whoosh_heavy', hit='hit_heavy', meter=160, name='Heavy Slash'),
        'cr_H': mv(anim='light_slash_crouching', speed=0.8, active=[(2, 5)], box=(8, -90, 118, 0), dmg=85, stun=24, bstun=16, hs=12, pb=2.4, kd=True,
                   swing='whoosh_heavy', hit='hit_heavy', meter=160, name='Crouching Heavy'),
        'j_H': mv(anim='light_slash_jumping', speed=0.85, active=[(2, 5)], box=(0, -125, 92, -5), dmg=85, stun=24, bstun=16, hs=12, height='high', kd=True,
                  swing='whoosh_heavy', hit='hit_heavy', air=True, meter=160, name='Jumping Heavy'),
        'st_K': mv(anim='kicks_standing_crouching', frames=(0, 3), speed=1.25, active=[(1, 2)], box=(8, -102, 80, -40), dmg=40, stun=17, bstun=11, hs=8,
                   pb=1.6, name='Kick'),
        'cr_K': mv(anim='kicks_standing_crouching', frames=(4, 7), speed=1.1, active=[(5, 6)], box=(8, -32, 100, 0), dmg=36, stun=22, bstun=11, hs=8,
                   height='low', kd=True, name='Low Sweep'),
        'j_K': mv(anim='kicks_standing_crouching', frames=(0, 3), speed=1.0, active=[(1, 2)], box=(0, -92, 70, -18), dmg=42, stun=18, bstun=11,
                  height='high', air=True, name='Jumping Kick'),
        # specials: 236 / 214 / 623 + slash button
        'sp_236': mv(anim='special_shizune_shuriken', speed=1.25, active=[(5, 7)], box=(40, -122, 330, -62), dmg=70, stun=24, bstun=16, hs=10,
                     pb=1.5, swing='sp_shuriken', hit='hit_medium', kind='special', cancel=False, meter=200, name='Shizune Shuriken'),
        'sp_214': mv(anim='special_bakuen_ryuu', speed=1.15, active=[(3, 4), (5, 6), (7, 8)], box=(15, -200, 118, 0), dmg=44, stun=24, bstun=14,
                     hs=7, kd=False, swing='sp_fire', hit='hit_medium', kind='special', cancel=False, meter=200, launch=7, name="Baku'en Ryuu"),
        'sp_623': mv(anim='special_bakuen_ryuu', speed=1.3, active=[(3, 4), (5, 6), (7, 8)], box=(5, -205, 105, 0), dmg=46, stun=24, bstun=14,
                     hs=7, swing='sp_fire', hit='hit_medium', kind='special', cancel=False, invuln=4, meter=200, launch=7, name="Baku'en Ryuu (rising)"),
        'super': mv(anim='super_weapon_flipping', speed=1.1, active=[(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)], box=(-20, -210, 145, 0),
                    dmg=42, stun=30, bstun=20, hs=9, kd=False, swing='sp_fire', hit='hit_heavy', kind='super', cancel=False, invuln=40, launch=8,
                    name='Weapon Flipping'),
    },
}

CHARLOTTE = {
    'id': 'char2_charlotte',
    'name': 'CHARLOTTE',
    'title': 'Baroque Rose Chevalier',
    'bio': ['Weapon: cup-hilt rapier', 'Style: noble fencing', 'Specials: Power Gradation, Tri-Slash, Splash Fount'],
    'anims': {'idle': 'fighting_stance', 'walk_f': 'walking_forwards', 'walk_b': 'walking_backwards', 'run': 'running',
              'crouch': 'crouching_ducking', 'jump_n': 'jump_neutral', 'jump_f': 'jump_forwards',
              'jump_b': 'jump_backwards', 'dash_f': 'ground_roll', 'dash_b': 'jump_backwards',
              'hurt': 'hitstun_knockdown_ko', 'block': 'block_clash', 'victory': 'victory_taunt',
              'select': 'selection', 'turn': 'turning_around', 'throw': 'grab_throw'},
    'moves': {
        'st_L': mv(anim='light_thrust_standing', speed=1.35, active=[(2, 5)], box=(10, -108, 126, -66), dmg=28, name='Light Thrust'),
        'cr_L': mv(anim='light_thrust_crouching', speed=1.35, active=[(2, 5)], box=(10, -66, 122, -10), dmg=26, name='Crouching Light'),
        'j_L': mv(anim='light_thrust_jumping', speed=1.2, active=[(2, 5)], box=(0, -112, 112, -30), dmg=32, height='high', air=True, name='Jumping Light'),
        'st_M': mv(anim='medium_slash_standing', speed=1.3, active=[(3, 6)], box=(10, -92, 132, -34), dmg=52, stun=20, bstun=13, hs=9, pb=2.0,
                   swing='whoosh_med', hit='hit_medium', meter=120, lunge=(2, 5, 1.6), name='Lunge'),
        'cr_M': mv(anim='light_thrust_crouching', speed=1.0, active=[(2, 5)], box=(10, -76, 132, -8), dmg=48, stun=19, bstun=12, hs=9, pb=2.0,
                   swing='whoosh_med', hit='hit_medium', meter=120, name='Crouching Medium'),
        'j_M': mv(anim='light_thrust_jumping', speed=1.0, active=[(2, 5)], box=(0, -118, 120, -16), dmg=52, stun=20, bstun=13, hs=9, height='high',
                  swing='whoosh_med', hit='hit_medium', air=True, meter=120, name='Jumping Medium'),
        'st_H': mv(anim='hard_slash_standing', speed=1.2, active=[(3, 6)], box=(5, -172, 108, -20), dmg=88, stun=26, bstun=18, hs=12, pb=2.6, kd=True,
                   swing='whoosh_heavy', hit='hit_heavy', meter=160, name='Rising Crescent'),
        'cr_H': mv(anim='light_thrust_crouching', speed=0.8, active=[(2, 5)], box=(10, -92, 130, 0), dmg=84, stun=24, bstun=16, hs=12, pb=2.4, kd=True,
                   swing='whoosh_heavy', hit='hit_heavy', meter=160, name='Crouching Heavy'),
        'j_H': mv(anim='light_thrust_jumping', speed=0.85, active=[(2, 5)], box=(0, -125, 125, -5), dmg=84, stun=24, bstun=16, hs=12, height='high', kd=True,
                  swing='whoosh_heavy', hit='hit_heavy', air=True, meter=160, name='Jumping Heavy'),
        'st_K': mv(anim='kicks_standing_crouching', frames=(0, 3), speed=1.25, active=[(1, 2)], box=(8, -100, 76, -38), dmg=38, stun=17, bstun=11, hs=8,
                   pb=1.6, name='Kick'),
        'cr_K': mv(anim='kicks_standing_crouching', frames=(4, 7), speed=1.1, active=[(5, 6)], box=(8, -32, 98, 0), dmg=34, stun=22, bstun=11, hs=8,
                   height='low', kd=True, name='Low Sweep'),
        'j_K': mv(anim='kicks_standing_crouching', frames=(0, 3), speed=1.0, active=[(1, 2)], box=(0, -92, 68, -18), dmg=40, stun=18, bstun=11,
                  height='high', air=True, name='Jumping Kick'),
        'sp_236': mv(anim='special_power_gradation', speed=1.15, active=[(3, 4), (5, 6), (7, 8)], box=(30, -205, 125, 0), dmg=36, stun=24, bstun=14,
                     hs=7, swing='sp_beam', hit='hit_medium', kind='special', cancel=False, meter=200, launch=7, name='Power Gradation'),
        'sp_214': mv(anim='special_tri_slash', speed=1.2, active=[(2, 3), (4, 5), (6, 7)], box=(15, -135, 108, -22), dmg=34, stun=22, bstun=14, hs=7,
                     swing='sp_tri', hit='hit_medium', kind='special', cancel=False, meter=200, name='Tri-Slash'),
        'sp_623': mv(anim='special_splash_fount', speed=1.3, active=[(2, 3), (4, 5), (6, 7)], box=(-5, -205, 80, 0), dmg=32, stun=24, bstun=14, hs=7,
                     swing='sp_splash', hit='hit_medium', kind='special', cancel=False, invuln=4, meter=200, launch=7, name='Splash Fount'),
        'super': mv(anim='super_crystal_rose', speed=1.1, active=[(2, 3), (4, 5), (6, 7), (8, 9), (10, 11)], box=(-70, -205, 155, 0), dmg=48,
                    stun=30, bstun=20, hs=9, swing='sp_beam', hit='hit_heavy', kind='super', cancel=False, invuln=40, launch=8, name='Crystal Rose'),
    },
}

ROSTER = [HANZO, CHARLOTTE]
BY_ID = {c['id']: c for c in ROSTER}
