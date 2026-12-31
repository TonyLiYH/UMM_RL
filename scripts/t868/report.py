"""Table of counted hits under each main intervention, alongside paired changes."""
from summary import REPORT,load


def run():
    rows=load(REPORT/'decision-summary.json')
    lines=['# T868　原本正确的预测保留了多少','',
           '[预设补测](first-report.md) · [保留维数和置零对照](rank-check.md) · [全部干预与逐对读数](decision-summary.json) · [执行清单](../../runs/ummfd-1231-d79/manifest.json)','',
           '固定 Janus-Pro-1B 的真实历史。T 为固定前缀后的文本，I 为图像码。o 为注意力输出，down 为前馈下投影。每折 8 对。保留率等于改动后仍正确的位置数除以原来正确的位置数。新答对的位置另计。KL 取原预测分布到干预后分布，按目标平均再按图对等权。','',
           '|矩阵和折|任务|干预|原正确 / 总数|仍正确|保留率［95% 区间］|新增正确|净变化|预测改变率|KL|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    contrasts=['','## 本任务与另一任务方向的保留率差','',
               '同一输出任务，只比较两次干预时仍保留的原正确位置。正值表示本任务方向保住更多。单位为百分点。区间按图对配对重抽 2000 次，只描述本折样本。','',
               '|矩阵和折|任务|等预算削弱|全部移除|只保留|','|---|---|---:|---:|---:|']
    for k,v in rows.items():
        t=k[-1]
        alt='T' if t=='I' else 'I'
        for key,name in [('dose0_'+t,'等预算削弱本任务'),('drop_'+t,'完全删除本任务'),
                         ('keep16_'+t,'只保留本任务'),('keep16_'+alt,'只保留另一任务'),('zero','矩阵置零')]:
            d=v['arms'][key]
            ci=d['ci_keep']
            interval='无原正确位置' if not ci else f"{d['retention']:.2%} [{ci[0]:.2%}, {ci[1]:.2%}]"
            lines.append(f"|{k[:-1]}|{t}|{name}|{d['correct']}/{d['n']}|{d['retained']}|{interval}|{d['gained']}|{d['net']:+}|{d['flip_rate']:.2%}|{d['kl']:.5g}|")
        def pp(tag):
            d=v['retention_contrast'][tag]
            ci=d['ci']
            return '缺失' if not ci else f"{100*d['own_minus_other']:+.2f} [{100*ci[0]:+.2f}, {100*ci[1]:+.2f}]"
        contrasts.append(f'|{k[:-1]}|{t}|'+ '|'.join(map(pp,['dose0','drop','keep16']))+'|')
    lines+=contrasts+['','这是一项看过部分损失后的探索性补测。相同照片在不同矩阵上重复测量。位置和噪声都不能当作独立样本。保留原来正确的图像码不等于维持整张图像的质量。注意力 o1（第二折）作业与另一任务短时共用同一张卡，耗时不作独占性能依据。']
    (REPORT/'result-summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    run()
