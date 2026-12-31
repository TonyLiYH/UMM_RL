"""Count repeated first words without exporting any images or full prompts."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

data = Path(sys.argv[1]).read_bytes()
rows = json.loads(data)['rows'].values()
print(json.dumps(dict(index_sha256=hashlib.sha256(data).hexdigest(),
                      counts={s: Counter(v['prompt'].split()[0] for v in rows if v['split']==s)
                              for s in ('fit','cal','test')}),indent=1))
