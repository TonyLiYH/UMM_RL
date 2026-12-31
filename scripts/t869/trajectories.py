"""Exploratory diagnostic. Identical generated histories up to the first sampled change."""
import numpy as np
from summary import RAW, REPORT, load, CFG


def main():
    cfg = load(CFG/'free.json')
    ans = ['# 同一输入和随机数下，输出多久开始不同', '',
           '这是生成轨迹变化，不能据此推断任务损伤。两次解码在第一处不同之前共享全部已生成历史。图像复用每步相同随机数。文本贪心，重复种子只计一次。图像位置从 1 开始，按变动样本计算中位数。每折 12 段文本，24 张图。', '',
           '|折|操作|整段词元不同|图像码序列不同|第一个图像码已不同|首处图像差异位置中位数|',
           '|---|---|---:|---:|---:|---:|']
    for h in (0,1):
        roots = [RAW / f't869_janus_test_fp32_{2*h+i}of4_a1' for i in (0,1)]
        val = load(roots[0]/'values.json')
        def pack(arm):
            v = []
            for root in roots:
                with np.load(root/(arm+'.npz'), allow_pickle=False) as f:
                    v.append(f['codes'])
            return np.concatenate(v)
        ref = pack('sham')
        for key in cfg['arms']:
            different = sum(a['tokens'] != b['tokens'] for a,b in
                            zip(val['sham']['captions'],val[key]['captions'],strict=True))
            diff = ref != pack(key)
            positions = np.argmax(diff, axis=1)[diff.any(1)] + 1
            med = np.median(positions) if len(positions) else '无'
            ans.append(f'|{h+1}|{key}|{different}|{len(positions)}|{diff[:,0].sum()}|{med}|')
    (REPORT/'trajectories.md').write_text('\n'.join(ans)+'\n')


if __name__ == '__main__':
    main()
