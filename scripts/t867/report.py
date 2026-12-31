"""Summarize all pre-specified cells without mixing units or screening negative outcomes."""
from summary import REPORT,load


def show(x):
    return f'{x:+.6g}'


def run():
    data=load(REPORT/'coverage-summary.json')
    lines=['# T867　高覆盖方向的损伤与保留','',
       '[预设检验](first-report.md) · [等秩配对保留](paired-keep.md) · [全部读数、逐对结果和区间](coverage-summary.json) · [执行清单](../../runs/ummfd-1231-d78/manifest.json)','',
       '开发集，探索性比较。每项以未参加本折拟合的 8 个图对为单位。T 为文本事实短语，I 为图像。o 为注意力输出，down 为前馈下投影。两折互换拟合与评估。各表数值均按图对等权。每次只临时修改一张矩阵。用正值表示相对原模型损失上升。表中的小数使用原始损失单位，跨任务不比较绝对量。','',
       '## 同一权重改动量下，哪种生成受损','',
       '每行固定评价任务。前三个损伤列依次采用本任务、另一任务和三个同秩随机候选的平均值。选择性要求本任务真实升损且高于另两列。两档均通过还要求半剂量得到同样方向。匹配信号列另外用拟合输入把两个候选对本层的均方根影响配平，报告此时本任务减另一任务的损伤差。单独一个正差不意味着真实升损。','',
       '|模型与位置|任务|覆盖率|本任务损伤|另一方向|随机均值|两档均通过|匹配信号后的差|',
       '|---|---|---:|---:|---:|---:|---|---:|']
    detail=['','## 全量删去、只保留、矩阵置零','',
       '完全删去与只保留对应的改变量不同。二者用于检验必要性和剩余功能，不参与等预算的主判定。区间为按图对重抽 2000 次的 95% 描述区间。秩为 16。其他层及残差路径照常工作。','',
       '|模型与位置|任务|完整删除［区间］|只保留本任务|只保留另一任务|只保留随机均值|整矩阵置零|相对置零的收益|',
       '|---|---|---:|---:|---:|---:|---:|---:|']
    curves=['','## 只保留本任务候选，改变维数','',
       '每个数字单元格为覆盖率和损失增量。最后两列在固定秩 16、同折、同矩阵、同评价任务内，对文本、图像及三个随机基计算 Spearman 相关。只有五个方向组，包含三个近似零覆盖的随机方向，仅作描述。删去对应升损，保留对应降损。','',
       '|模型与位置|任务|秩 8|秩 16|秩 32|覆盖与等预算损伤|覆盖与保留收益|',
       '|---|---|---:|---:|---:|---:|---:|']
    for f,rows in data.items():
        assert len(rows)==8
        for k,v in rows.items():
            t=k[-1]
            c=v['comparisons']
            h=c['dose0']
            full=c['drop']['own']
            keep=c['keep16']
            p=f'|{f} {k[:-1]}|{t}|'
            vals=[show(h[s]['mean']) for s in ['own','other','random']]
            ok='是' if h['gate'] and c['dose1']['gate'] else '否'
            lines.append(p+f"{v['coverage'][t+'16']:.2%}|"+'|'.join(vals)+'|'+ok+'|'+
                         show(c['matched_signal']['preference']['mean'])+'|')
            ss=[show(keep[q]['mean']) for q in ['own','other','random']]
            ss.extend([show(v['effects']['zero']['mean']),show(keep['benefit']['mean'])])
            detail.append(p+show(full['mean'])+' ['+', '.join(map(show,full['ci']))+']|'+'|'.join(ss)+'|')
            vals=[]
            for r in ['8','16','32']:
                vals.append(f"{v['coverage'][t+r]:.2%} / "+show(v['effects']['keep'+r+'_'+t]['mean']))
            curves.append(p+'|'.join(vals)+'|'+show(h['coverage_rank_corr'])+'|'+show(keep['coverage_rank_corr'])+'|')
    lines+=detail+curves+['','完整字段还保留每一档的实际范数、单独随机方向、逐对损伤、逐对留一均值、符号数和重抽区间。重抽不含重新拟合的不确定性。原模型文本只评价给定前缀后的目标，图像为给定真实历史的图像码或 Show-o2 固定早期时刻的速度误差。不能将覆盖率或原生损失直接换算为自由生成质量。']
    (REPORT/'result-summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    run()
