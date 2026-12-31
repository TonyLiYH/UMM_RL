"""Render T869 trial counts, uncertainty, sensitivity and mean control values."""
from summary import REPORT, load


LABEL = dict(sham='原模型', dose0_T='弱化文本', dose0_I='弱化图像',
             dose0_R0='弱化随机 1', dose0_R1='弱化随机 2', dose0_R2='弱化随机 3',
             drop_T='完整删除文本', drop_I='完整删除图像',
             keep16_T='只留文本', keep16_I='只留图像', keep16_R0='只留随机 1', zero='整张矩阵置零')


def effect(r):
    return '无原命中' if r['pp'] is None else '{:+.2f} [{:+.2f}, {:+.2f}]'.format(r['pp'], *r['ci'])


def run():
    d = load(REPORT/'free-summary.json')
    result = ['# T869　新场景自由生成与原有事实保持', '',
              '[开发协议](first-report.md) · [匿名核查](blind-result.md) · [首处差异](trajectories.md) · [逐场景读数](free-summary.json) · [运行清单](../../runs/ummfd-1231-d80/manifest.json)', '',
              'Janus-Pro-1B 第 11 层注意力输出。两折指用 T867 两批拟合照片得出的两套基，均在同一批新场景上测。文本贪心生成，每折 12 段。图像有两个配对的随机种子，每折 24 幅。每条输出两种目标色。重复基线只算一次。', '',
              '## 本任务方向与对照相比，多丢了多少原本正确的颜色', '',
              '单位为百分点。比较等量削弱本任务与另一任务、等量削弱本任务与三个随机方向的均值、完全删除本任务与另一任务，前三列正值表示本任务方向改动丢失更多。最后一列为只保留本任务相对矩阵置零的保留率收益。描述区间按六个无序色对重抽 2000 次，保留各次序和种子。', '',
              '|输出与拟合折|弱化对另一组|弱化对随机|完全删去对另一组|只保留相对置零|本折弱化通过|',
              '|---|---:|---:|---:|---:|---|']
    details = ['', '## 原有命中和新的命中', '',
               '丢失与新增分别逐目标色计。顺序按场景计，文本查首次出现顺序，图像查每种目标色主要落在哪一侧。多报只统计另外两种调色板颜色。颜色的出现不能证明数量、形状或语义绑定都正确。', '']
    sensitivity = ['', '## 图像色彩面积阈值复查', '',
                   '|折|面积|基线两种子各命中数 / 24|等量削弱图像对文本|等量削弱图像对随机|',
                   '|---|---|---|---:|---:|']
    for h in [0,1]:
        for t in ['T','I']:
            label = ('文本' if t == 'T' else '图像') + ' · ' + str(h+1)
            q = d[str(h)+t+'0.02']
            r = q['contrasts']
            v = '基线过弱' if q['weak'] else '是' if q['gate'] else '否'
            result.append('|'+label+'|'+'|'.join(effect(r[key]) for key in ('dose0','random','drop','keep_over_zero'))+'|'+v+'|')
            details.extend(['### '+label, '', '|干预|仍正确 / 原命中|丢失|新增|干预后命中 / 目标|顺序正确 / 场景|多报|',
                            '|---|---:|---:|---:|---:|---:|---:|'])
            for arm, a in q['arms'].items():
                details.append(f"|{LABEL[arm]}|{a['retained']}/{a['origin']}|{a['lost']}|{a['gained']}|{a['right']}/{a['total']}|{a['ordered']}/{a['total']//2}|{a['extra']}|")
            details.append('')
        for p in [.01,.02,.04]:
            q = d[str(h)+'I'+str(p)]
            r = q['contrasts']
            counts = '、'.join(map(str,q['arms']['sham']['per_seed']))
            sensitivity.append(f"|{h+1}|{p:.0%}|{counts}|{effect(r['dose0'])}|{effect(r['random'])}|")
    (REPORT/'result-summary.md').write_text('\n'.join(result+details+sensitivity)+'\n')


if __name__ == '__main__':
    run()
