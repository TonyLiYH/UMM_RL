"""Bind native (image, prompt) entries to the verified T710 image order."""
from hashlib import sha256


def indexed(photos, root, digest, expected):
    assert len(photos) == 32
    rows = []
    listing = []
    for index, (image, caption) in enumerate(photos):
        rel = f'micro-split-images/{index:03d}.png'
        fingerprint = digest(root / rel)
        assert isinstance(caption, str) and caption.strip()
        listing.append(f'{fingerprint}  {rel}\n')
        rows.append((index, image, caption, fingerprint))
    assert sha256(''.join(listing).encode()).hexdigest() == expected
    return rows
