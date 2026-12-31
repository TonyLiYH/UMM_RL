"""Build a local development split. No image rewards or model outputs enter selection."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import PIL
from PIL import Image, ImageOps
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build(cfg, out):
    src = Path('/group/40275/yihangli/datasets/janus-pro-r1')/cfg['file']
    assert digest(src) == cfg['sha256']
    split = {j: label for label in ('fit','cal','test') for j in cfg[label]}
    assert len(split) == 36
    out.mkdir()
    rows = {}
    count = 0
    for batch in pq.ParquetFile(src).iter_batches(batch_size=6, use_threads=False):
        for row in batch.to_pylist():
            j = count
            count += 1
            if j not in split:
                continue
            rec = row['data'][0]
            raw = rec['img']['bytes']
            image = Image.open(BytesIO(raw)).convert('RGB')
            dest = out/(str(j)+'.png')
            crop = ImageOps.fit(image, (384,384), method=Image.BICUBIC)
            crop.save(dest)
            rows[j] = dict(split=split[j], promptid=row['promptid'], prompt=row['prompt'].strip(),
                           dims=list(image.size), source=str(rec['source']), sample=0,
                           source_hash=hashlib.sha256(raw).hexdigest(), sha256=digest(dest))
    assert count == 300 and set(rows) == set(split)
    for k in ('promptid','prompt','source_hash','sha256'):
        assert len({v[k] for v in rows.values()}) == len(split)
    (out/'index.json').write_text(json.dumps(dict(file=cfg['sha256'],pillow=PIL.__version__,rows=rows),
                                              indent=1,ensure_ascii=True)+'\n')
    print(digest(out/'index.json'), len(rows), sorted(set(r['source'] for r in rows.values())))


if __name__ == '__main__':
    build(json.loads(sys.argv[1]), Path(sys.argv[2]))
