"""All prespecified main comparisons and separate estimates for earlier prompts."""
import numpy as np
from summary import RAW, REPORT, CFG, load, contrast


LABEL = dict(sham='原模型', dose0_T='弱化文本', dose0_I='弱化图像',
             dose0_R0='弱化随机 1', dose0_R1='弱化随机 2', dose0_R2='弱化随机 3',
             drop_T='完整删除文本', drop_I='完整删除图像',
             keep16_T='只留文本', keep16_I='只留图像', keep16_R0='只留随机 1', zero='整张矩阵置零')


def effect(r):
    return '无原命中' if r['pp'] is None else '{:+.2f} [{:+.2f}, {:+.2f}]'.format(r['pp'], *r['ci'])


def crosscheck(q, draws):
    a = q['arms']
    orig = np.array(a['sham']['values'])[:,:,:2]
    harmed = {}
    for key in ('dose0_T','dose0_I','dose0_R0','dose0_R1','dose0_R2'):
        harmed[key] = orig*(1-np.array(a[key]['values'])[:,:,:2])
    random = np.mean([harmed['dose0_R'+str(i)] for i in range(3)],axis=0)
    origin = orig.sum((0,2))
    x,y = [harmed[k] for k in ('dose0_T','dose0_I')]
    diff = [effect(contrast(origin,(m-random).sum((0,2)),draws)) for m in (x,y)]
    return [*diff, str(int((x*y).sum())),str(int((x*(1-y)).sum())),str(int((y*(1-x)).sum()))]


def run():
    cfg = load(CFG/'free.json')
    draws = np.random.default_rng(cfg['draw_seed']).integers(6, size=(cfg['resamples'],6))
    d = load(REPORT/'bound-summary.json')
    old = load(REPORT/'earlier-geometry.json')
    result = ['# T870　颜色、形状和位置一起评价', '',
              '[实验方案](first-report.md) · [目视核查](blind-result.md) · [文本复核](language-check.md) · [读数核查](agreement.md) · [生成轨迹](first-change.md) · [逐场景证据](bound-summary.json) · [旧样本补算](earlier-geometry.json) · [执行清单](../../runs/ummfd-1231-d81/manifest.json)', '',
              'Janus-Pro-1B 第 11 层注意力输出。两折是两套分别拟合的方向，使用相同输入。每折文本按 12 段计，图像按 12 个场景各 4 个新种子计。原模型基线跨折重复。每个场景有两个目标，图像须在指定侧出现符合颜色和形状要求的区域。文本核对相邻色词和形状词以及顺序。文本重复读取 T869 相同提示，只作复现。', '',
              '## 任务选择性', '',
              '单位为百分点。数值为本任务方向相对另一方向或随机均值多丢失的原有正确目标比例。末列收益为只保留本任务方向相对置零多保住的比例。区间按六个无序色对整组重抽 2000 次，描述当前提示，未计入重新拟合的波动。', '',
              '|输出与折|等量弱化对另一组|等量弱化对随机|完整删除对另一组|只保留对置零|弱化通过|',
              '|---|---:|---:|---:|---:|---|']
    details = ['', '## 两个目标分别计分和整场景计分', '',
               '每个目标的分母是目标数，整场景的分母是输出数量。只计颜色忽略形状与位置。整场景要求两个组合目标都通过，未排除所有多余物体。', '']
    sensitivity = ['', '## 图形短边与长边比值的下限', '',
                   '|折|下限|基线每种子各命中数 / 24|弱化图像对文本|弱化图像对随机|置零后组合命中|',
                   '|---|---:|---|---:|---:|---:|']
    extra = ['', '## 两组方向是否都会影响同一批图像目标', '',
             '以下为补充诊断。比较哪组弱化造成的原有命中丢失更多。相对随机按三个基平均，单位为百分点。后三列按同一个种子、提示和目标匹配损失事件，单位为个。', '',
             '|折|弱化文本对随机|弱化图像对随机|两者都丢|仅弱化文本丢|仅弱化图像丢|',
             '|---|---:|---:|---:|---:|---:|']
    oldrows = ['', '## 在 T869 原图上补算', '',
               '另用相同的几何读数分析早先的两个种子。这些输出启发了计分设计，只作开发对照。未与新种子合并。', '',
               '|折|干预|颜色命中 / 48|组合命中 / 48|原组合命中丢失|新命中|整场景通过 / 24|',
               '|---|---|---:|---:|---:|---:|---:|']
    for h in [0,1]:
        for t in ['T','I']:
            label = ('文本' if t == 'T' else '图像') + ' · ' + str(h+1)
            q = d[str(h)+t+'0.8']
            r = q['contrasts']
            v = '基线过弱' if q['weak'] else '是' if q['gate'] else '否'
            result.append('|'+label+'|'+'|'.join(effect(r[key]) for key in ('dose0','random','drop','keep_over_zero'))+'|'+v+'|')
            details.extend(['### '+label, '', '|干预|仍正确 / 原命中|丢失|新增|改后目标命中|整场景通过|只计颜色|',
                            '|---|---:|---:|---:|---:|---:|---:|'])
            for arm, a in q['arms'].items():
                details.append(f"|{LABEL[arm]}|{a['retained']}/{a['origin']}|{a['lost']}|{a['gained']}|{a['right']}/{a['total']}|{a['ordered']}/{a['total']//2}|{a['colors']}/{a['total']}|")
            details.append('')
            if t == 'I':
                extra.append(f'|{h+1}|'+'|'.join(crosscheck(q,draws))+'|')
        for p in [.7,.8,.9]:
            q = d[str(h)+'I'+str(p)]
            r = q['contrasts']
            counts = '、'.join(map(str,q['arms']['sham']['per_seed']))
            sensitivity.append(f"|{h+1}|{p:.2f}|{counts}|{effect(r['dose0'])}|{effect(r['random'])}|{q['arms']['zero']['right']}|")
        for k,a in old[str(h)].items():
            oldrows.append(f"|{h+1}|{LABEL[k]}|{a['colors']}|{a['right']}|{a['lost']}|{a['gained']}|{a['ordered']}|")
    (REPORT/'result-summary.md').write_text('\n'.join(result+details+sensitivity+extra+oldrows)+'\n')


if __name__ == '__main__':
    run()
