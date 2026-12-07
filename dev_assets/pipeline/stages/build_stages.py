#!/usr/bin/env python3
"""
Build every stage asset.   usage:  python3 build_stages.py [repo_root] [1|2|all]
  game-ready sprites/layers  -> <repo>/assets/stages/<stage>/
  dev-only passes (normal / displacement / albedo / emissive / specular) -> <repo>/dev_assets/stages/<stage>/
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def preview(layers, size=(1366, 768), name='preview.png', out=None):
    """Flatten a 1366x768 viewport (centre of the stage) as a quick-look thumbnail."""
    vw, vh = size
    comp = Image.new('RGBA', (vw, vh), (0, 0, 0, 255))
    for path, par in layers:
        im = Image.open(path).convert('RGBA')
        off = int((im.width - vw) * 0.5)
        comp.alpha_composite(im, (0, 0), (off, 0, off + vw, min(vh, im.height))) if im.width >= vw else None
    comp.convert('RGB').save(os.path.join(out, name), optimize=True)


def stage1(root):
    from stage1_sky import build_sky
    from stage1_fg import build_fg
    from stage1_anim import build_anim
    sid = 'stage1_gallows_hollow'
    out = os.path.join(root, 'assets', 'stages', sid)
    dev = os.path.join(root, 'dev_assets', 'stages', sid)
    os.makedirs(out, exist_ok=True)
    os.makedirs(dev, exist_ok=True)
    build_sky(out, dev)
    build_fg(out, dev)
    anim = build_anim(out, dev)
    meta = dict(id=sid, name="Gallows Hollow", viewport=[1366, 768], layers=[
        dict(file='stage1_layer0_sky.png', size=[1700, 768], parallax=0.5, kind='background'),
        dict(file='stage1_layer1_foreground.png', size=[2048, 768], parallax=1.0, kind='foreground-alpha')],
        animations=[anim])
    json.dump(meta, open(os.path.join(out, 'stage.json'), 'w'), indent=1)
    preview([(os.path.join(out, 'stage1_layer0_sky.png'), .5), (os.path.join(out, 'stage1_layer1_foreground.png'), 1)], out=out, name='stage1_preview.png')
    return meta


def stage2(root):
    from stage2_shrine import build_stage2
    return build_stage2(root)


if __name__ == '__main__':
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(HERE, '..', '..', '..'))
    which = sys.argv[2] if len(sys.argv) > 2 else 'all'
    if which in ('1', 'all'):
        stage1(root)
    if which in ('2', 'all'):
        stage2(root)
    print('stages built ->', root)
