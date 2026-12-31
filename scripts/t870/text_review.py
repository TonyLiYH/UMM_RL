"""Record every template and flagged omission for manual inspection after scoring."""
from collections import Counter
import re
from summary import CFG, REPORT, RAW, load, targets
from geometry import text_readout


def review():
    config = load(CFG/'free.json')
    rows = targets(config)
    templates = Counter()
    exceptions = []
    for h in (0,1):
        data = load(RAW/f't870_janus_test_fp32_{2*h}of4_a1'/'values.json')
        for key,v in data.items():
            for row, response in zip(rows,v['captions'],strict=True):
                s = response['text']
                exact = text_readout(row,s,config)
                for t,w in zip(row['targets'],['C1','C2']):
                    s = re.sub(r'\b'+config['colors'][t]+r'\b',w,s,flags=re.I)
                for t,w in zip(row['shapes'],['S1','S2']):
                    s = re.sub(r'\b'+t+r'\b',w,s,flags=re.I)
                templates[s] += 1
                if not exact[2] or 'also round but' in s:
                    exceptions.append(f"|{h+1}|{key}|{row['id']}|{sum(exact[:2])}|{exact[3]}|{response['text']}|")
    assert sum(templates.values()) == 288
    lines = ['# T870 文本语义复核', '',
             '保留原评分。先列出未通过的句子和有额外形状描述矛盾的句子，再列出全量回答形式。折内重复生成只计一次。', '',
             '|折|操作|场景|相邻词命中|提及颜色数|原回答|','|---|---|---|---:|---:|---|',*exceptions,'',
             'C1、S1 和 C2、S2 分别代指目标左、右物体的颜色与形状。下表含重复对照。','',
             '|条数|句式|','|---|---|', *[f'|{n}|{s}|' for s,n in templates.most_common()]]
    (REPORT/'language-check.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    review()
