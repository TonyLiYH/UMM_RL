"""Compare two equal-rank subspaces without using the three randoms for ordering."""
from summary import REPORT, load


def run():
    data = load(REPORT / 'coverage-summary.json')
    lines = ['# T867　只保留同样数量的方向，较高覆盖能否预测较低损失', '',
             '每行只用一项生成任务评测同一矩阵。列出本任务和另一任务的 16 维覆盖率。收益为只留另一组时的损失减只留本任务方向时的损失。正数表示覆盖较高的本任务组效果较好。两组的秩相同，保留下来的权重范数可以不同。最后一列改用矩阵置零作参考。区间按图对配对重抽 2000 次。', '',
             '|模型与位置|任务|本任务覆盖|另一组覆盖|相对另一组收益［95% 区间］|有收益的图对|相对置零收益［95% 区间］|',
             '|---|---|---:|---:|---:|---:|---:|']
    def interval(q):
        lo, hi = q['ci']
        return f"{q['mean']:+.5g} [{lo:+.5g}, {hi:+.5g}]"
    for family, rows in data.items():
        for k, v in rows.items():
            t = k[-1]
            alt = 'T' if t == 'I' else 'I'
            a, b = [v['coverage'][s + '16'] for s in [t, alt]]
            q = v['comparisons']['keep16']
            pref = q['preference']
            assert a > b
            lines.append(f"|{family} {k[:-1]}|{t}|{a:.2%}|{b:.2%}|{interval(pref)}|{pref['positives']}/8|{interval(q['benefit'])}|")
    lines += ['', '同一批图对在模型、矩阵和任务之间复用。计数只用于汇总方向，不将这些行当作独立检验。没有校正多重比较。']
    (REPORT / 'paired-keep.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    run()
