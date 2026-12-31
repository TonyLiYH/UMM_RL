"""Human-readable paired evidence from the committed numerical summaries."""
from summary import REPORT, load

TASKS = [('o','U','注意力 · 文本'),('o','G','注意力 · 图像'),
         ('down','U','前馈 · 文本'),('down','G','前馈 · 图像')]


def interval(xs, scale=1, digits=2):
    a,b,c = [f'{x*scale:.{digits}f}' for x in xs]
    return f'{a} [{b}, {c}]'


def render():
    x = load(REPORT/'mechanism-summary.json')
    y = load(REPORT/'audit.json')
    lines = ['# T871　开发验证的配对结果', '',
             '[结果解读](result-summary.md) · [预先约定的比较](first-report.md) · [补充检查](robustness-plan.md)', '',
             '每格按 16 个开发场景等权统计。方括号是场景配对重抽 2000 次的 95% 百分位区间。'
             '区间不含重新拟合方向的波动。负损失变化表示更贴近给定的目标序列。', '']

    def table(title, labels, rows):
        lines.extend(['## '+title, '', '| '+' | '.join(labels.split())+' |',
                      '|'+'---|'*len(labels.split())])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
        lines.append('')

    lines += ['C 是输入能量占比，D 是按剂量计算的层输出变化均方，B 是梯度的一阶带符号预测。'
              '评分器只在校准场景上拟合，并整族留出待评分的方向。各项按真实损失变化排序。', '']
    methods = ['C','D','B','CD','CDB']
    table('排序相关系数与符号准确率', '位置与任务 范围 读数 C D B CD CDB', [
        [label,scope,metric]+[(interval(z[k]['rho']) if metric=='相关' else f"{z[k]['sign']:.0%}") for k in methods]
        for site,s,label in TASKS for kind,scope in [('primary','去随机'),('all','全部')]
        for z in [x[site][s]['ranked'][kind]['score']] for metric in ('相关','同号')])
    table('加入证据后的排序相关增量', '位置与任务 CDB−C CDB−D CDB−B CDB−CD', [
        [label]+[interval(x[site][s]['ranked']['primary']['delta'][k]) for k in methods[:-1]]
        for site,s,label in TASKS])
    table('预测结果的敏感性', '位置与任务 原始C 原始D 原始B 原始B同号 去头部后CDB 超过随机幅度的上升/下降', [
        [label]+[f"{z['raw'+k]['rho'][0]:.2f}" for k in 'CDB']+
        [f"{z['rawB']['sign']:.0%}", f"{r['without_leaders']['CDB']:.2f}", f"{r['above']}/{r['below']}"]
        for site,s,label in TASKS for z in [x[site][s]['ranked']['primary']['score']] for r in [y[site+s]]])
    lines += ['去头部使用原预测，在 20 个非随机候选中去掉 T0 和 I0 后重算排序。随机幅度取三组随机改动平均损失变化的最大绝对值。', '',
              '以下损失均以每个目标的千分之一自然对数单位显示。T0 与 I0 是生成文本和图像时输入能量最高的四维组。', '']
    table('直接削弱权重的影响', '位置与任务 分组 损失变化 原命中/目标数 零命中场景 丢失 新增', [
        [label,k,interval(x[site][s]['actual'][k]['test'],1000),f"{c['original']}/{c['n']}",c['zero'],c[k]['lost'],c[k]['new']]
        for site,s,label in TASKS for c in [y[site+s]['counts']] for k in ('T0','I0')])
    lines += ['同任务组减另一组，文本取 T0 减 I0，图像取 I0 减 T0。正值表示弱化本任务的候选组后，损失相对更高。'
              '随机列改用三个随机组的均值作对照。输出配平对齐拟合期层输出改变量，权重改变量随之改变。', '']
    table('配对损失差', '位置与任务 等权重改动 相对随机 输出配平 输入能量配对数 配对平均差', [
        [label]+[interval(z[k],1000) for k in ('all','random','matched')]+
        [len(z['matches']),interval(z['energy_matched'],1000) if z['matches'] else '无可比组']
        for site,s,label in TASKS for z in [x[site][s]['contrast']]])
    table('阶段归因与交互', '位置与任务 分组 仅条件 仅预测 两阶段交互 首步全改', [
        [label,k,interval(t['cond']['loss'],1000),interval(t['pred']['loss'],1000),
         interval(t['interaction_loss'],1000),interval(t['all']['first'],1000)]
        for site,s,label in TASKS for k,t in x[site][s]['stage'].items()])
    table('两组相对损伤来自哪里', '位置与任务 仅条件 仅预测 预测差减条件差 首步 其余步骤', [
        [label]+[interval(z[k],1000) for k in ['cond','pred','stage_difference']]+
        [interval(y[site+s]['contrasts']['all'][k],1000) for k in ['first','rest']]
        for site,s,label in TASKS for z in [x[site][s]['contrast']]])
    table('图像生成的两条分支', '位置与任务 原始条件分支 原始空条件分支 引导后', [
        [label]+[interval(d[k],1000) for k in ['0','1','loss']]
        for site,s,label in TASKS if s=='G' for d in [y[site+s]['contrasts']['all']]])
    table('按参考图来源复查', '位置与任务 来源 场景数 相对损失差均值 CDB排序相关', [
        [label,src,n,f'{v*1000:.2f}',f"{y[site+s]['source'][src]['CDB']:.2f}"]
        for site,s,label in TASKS for src,(n,v) in x[site][s]['contrast']['by_source'].items()])
    return '\n'.join(lines)


if __name__ == '__main__':
    (REPORT/'paired-tables.md').write_text(render())
