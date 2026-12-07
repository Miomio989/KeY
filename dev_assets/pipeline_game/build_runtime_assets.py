#!/usr/bin/env python3
"""
KeY - runtime asset builder (v0.00.0.6)
=======================================
Turns the HD production sheets (assets/characters, assets/stages) into the compact, game-ready
INTERNAL-RESOLUTION atlases that the engine blits.

Render model of the engine
  * internal framebuffer 640x360  ->  nearest-neighbour x2  ->  1280x720 (720p)
  * every HD asset is therefore pre-scaled by  720/768 / 2 = 0.46875  (512px cell -> 240px, exact)
  * sprites are drawn 1:1 on the internal buffer, so they appear at 2x their stored size on screen

Processing per sprite frame
  1. the baked ground-shadow is removed (engine draws its own height-aware blob shadow)
  2. premultiplied-alpha Lanczos downscale (no dark/white fringes)
  3. light unsharp pass (keeps the 'hi-res pixel art' crispness after the nearest x2 upscale)
  4. trim to bounding box + shelf-pack into <=2048px atlases (+ JSON with per-frame offsets)

Usage:  python3 dev_assets/pipeline_game/build_runtime_assets.py <repo_root>
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

S = 0.46875
CELL = 240                    # 512 * S
PIVOT = (120, 218)            # (256, 466) * S  -> ground pivot of every sprite cell
FLOOR_HD = 700                # y of the fighting floor line in the 768px stage art
ATLAS_W = 2048
ATLAS_MAX_H = 2048


def clean_cell(cell):
    """Remove the baked contact shadow (dark, soft, low alpha, below the knees)."""
    arr = np.array(cell)
    a = arr[..., 3]
    mx = arr[..., :3].max(axis=-1)
    m = (a <= 140) & (mx <= 52)
    m[:400] = False
    arr[m, 3] = 0
    arr[arr[..., 3] < 6, 3] = 0
    return Image.fromarray(arr, 'RGBA')


def downscale(im, size):
    pm = im.convert('RGBa')
    pm = pm.resize(size, Image.LANCZOS)
    out = pm.convert('RGBA')
    r, g, b, a = out.split()
    rgb = Image.merge('RGB', (r, g, b)).filter(ImageFilter.UnsharpMask(radius=0.8, percent=45, threshold=2))
    r, g, b = rgb.split()
    return Image.merge('RGBA', (r, g, b, a))


class Packer:
    def __init__(self):
        self.atlases = []     # list of PIL images
        self.cur = None
        self.x = self.y = self.rowh = 0

    def _new(self):
        self.cur = Image.new('RGBA', (ATLAS_W, ATLAS_MAX_H), (0, 0, 0, 0))
        self.atlases.append(self.cur)
        self.x = self.y = self.rowh = 0

    def add(self, im):
        w, h = im.size
        if self.cur is None:
            self._new()
        if self.x + w > ATLAS_W:
            self.x = 0
            self.y += self.rowh + 1
            self.rowh = 0
        if self.y + h > ATLAS_MAX_H:
            self._new()
        self.cur.paste(im, (self.x, self.y))
        pos = (len(self.atlases) - 1, self.x, self.y)
        self.x += w + 1
        self.rowh = max(self.rowh, h)
        return pos

    def finish(self):
        out = []
        for im in self.atlases:
            bb = im.getbbox()
            hh = (bb[3] + 1) if bb else 1
            out.append(im.crop((0, 0, ATLAS_W, min(ATLAS_MAX_H, hh))))
        return out


def build_character(root, cid):
    src = os.path.join(root, 'assets', 'characters', cid)
    dst = os.path.join(root, 'assets', 'game', 'characters', cid)
    os.makedirs(dst, exist_ok=True)
    man = json.load(open(os.path.join(src, 'manifest.json')))
    sheets = {}
    packer = Packer()
    anims = {}
    for name, a in man['animations'].items():
        sh = sheets.get(a['sheet'])
        if sh is None:
            sh = sheets[a['sheet']] = Image.open(os.path.join(src, a['sheet'])).convert('RGBA')
        frames = []
        for f in a['frames']:
            cell = sh.crop((f['x'], f['y'], f['x'] + f['w'], f['y'] + f['h']))
            cell = clean_cell(cell)
            sm = downscale(cell, (CELL, CELL))
            bb = sm.getbbox()
            if bb is None:
                frames.append([0, 0, 0, 1, 1, 0, 0])
                continue
            tr = sm.crop(bb)
            ai, px, py = packer.add(tr)
            frames.append([ai, px, py, tr.width, tr.height, bb[0] - PIVOT[0], bb[1] - PIVOT[1]])
        anims[name] = {'ms': a['frame_duration_ms'], 'frames': frames,
                       'vfx': sorted({f['vfx'] for f in a['frames'] if f.get('vfx')})}
    files = []
    for i, im in enumerate(packer.finish()):
        fn = f'atlas_{i}.png'
        im.save(os.path.join(dst, fn), optimize=True)
        files.append(fn)
    # portraits (frame baked into the HD portrait is cropped away; UI re-frames them)
    p = Image.open(os.path.join(src, man['portrait'])).convert('RGBA')
    heads = {'char1_hanzo': (91, 5, 421, 335), 'char2_charlotte': (103, 5, 433, 335)}
    hb = heads.get(cid, (91, 5, 421, 335))
    downscale(p.crop(hb), (160, 160)).save(os.path.join(dst, 'portrait_head.png'), optimize=True)
    downscale(p.crop((16, 16, 496, 496)), (240, 240)).save(os.path.join(dst, 'portrait_full.png'), optimize=True)
    meta = {'id': cid, 'name': man['display_name'], 'scale': S, 'pivot': list(PIVOT),
            'atlases': files, 'anims': anims}
    json.dump(meta, open(os.path.join(dst, 'atlas.json'), 'w'), separators=(',', ':'))
    print(cid, len(anims), 'anims', sum(len(a['frames']) for a in anims.values()), 'frames',
          len(files), 'atlas(es)')


def build_stage(root, sid):
    src = os.path.join(root, 'assets', 'stages', sid)
    dst = os.path.join(root, 'assets', 'game', 'stages', sid)
    os.makedirs(dst, exist_ok=True)
    st = json.load(open(os.path.join(src, 'stage.json')))
    out = {'id': st['id'], 'name': st['name'], 'floor_y': int(round(FLOOR_HD * S)), 'layers': [], 'anims': []}
    for ly in st['layers']:
        im = Image.open(os.path.join(src, ly['file'])).convert('RGBA')
        size = (int(round(im.width * S)), int(round(im.height * S)))
        sm = downscale(im, size)
        fn = ly['file'].replace('stage1_', '').replace('stage2_', '')
        if ly['kind'] == 'background':
            sm.convert('RGB').save(os.path.join(dst, fn), optimize=True)
        else:
            sm.save(os.path.join(dst, fn), optimize=True)
        out['layers'].append({'file': fn, 'size': list(size), 'kind': ly['kind'],
                              'key': os.path.splitext(ly['file'])[0]})
    for an in st['animations']:
        cw = an.get('frame_w', an.get('cell_w'))
        ch = an.get('frame_h', an.get('cell_h'))
        sheet = Image.open(os.path.join(src, an['file'])).convert('RGBA')
        ncw, nch = int(round(cw * S)), int(round(ch * S))
        new = Image.new('RGBA', (ncw * an['cols'], nch * an['rows']), (0, 0, 0, 0))
        for r in range(an['rows']):
            for c in range(an['cols']):
                cell = sheet.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch))
                new.paste(downscale(cell, (ncw, nch)), (c * ncw, r * nch))
        fn = an['file'].replace('stage1_', '').replace('stage2_', '')
        new.save(os.path.join(dst, fn), optimize=True)
        e = {'file': fn, 'cw': ncw, 'ch': nch, 'cols': an['cols'], 'rows': an['rows'],
             'frames': an['frames'], 'fps': an['fps'], 'loop': an.get('loop', True),
             'layer': an['layer']}
        if 'place_x' in an:
            e['x'] = int(round(an['place_x'] * S))
            e['y'] = int(round(an['place_y'] * S))
        if 'strips' in an:
            e['strips'] = [{'name': s['name'], 'row': s['row'], 'x': int(round(s['x'] * S)),
                            'y': int(round(s['y'] * S))} for s in an['strips']]
        out['anims'].append(e)
    # preview thumbnail for the stage-select screen
    pv = Image.open(os.path.join(src, [f for f in os.listdir(src) if f.endswith('preview.png')][0])).convert('RGB')
    downscale(pv.convert('RGBA'), (320, 180)).convert('RGB').save(os.path.join(dst, 'preview.png'), optimize=True)
    json.dump(out, open(os.path.join(dst, 'stage.json'), 'w'), indent=1)
    print(sid, 'ok')


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else '.'
    for cid in ('char1_hanzo', 'char2_charlotte'):
        build_character(root, cid)
    for sid in ('stage1_gallows_hollow', 'stage2_vermilion_shrine'):
        build_stage(root, sid)
