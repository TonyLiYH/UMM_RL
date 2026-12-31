"""Compare blinded exact success with the paired box proxy on the fixed visual subset."""
from blind import cases, review
from summary import load, REPORT


def check():
    scores = load(REPORT/'bound-summary.json')['0I0.8']['arms']
    inspected = load(review)
    assert len(inspected) == len(cases) == 16
    lines = ['# 几何读数与匿名目视判断的一致性', '',
             '两种判定均要求两个目标都正确。目视还检查额外形状。记录两个标准不一致的全部样本。', '',
             '|匿名编号|场景|操作|目视|几何|一致|', '|---|---|---|---:|---:|---|']
    confusion = [[0,0],[0,0]]
    for j, ((i,arm), row) in enumerate(zip(cases,inspected)):
        auto = scores[arm]['values'][0][i][2]
        manual = row[2]
        confusion[manual][auto] += 1
        lines.append(f"|{j+1}|{i}|{arm}|{manual}|{auto}|{'是' if auto==manual else '否'}|")
    lines += ['',f'两者都失败 {confusion[0][0]}。两者都成功 {confusion[1][1]}。目视失败而几何通过 {confusion[0][1]}。目视成功而几何失败 {confusion[1][0]}。']
    print(lines[-1])
    (REPORT/'agreement.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    check()
