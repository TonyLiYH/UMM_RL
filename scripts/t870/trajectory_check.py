"""Compare first divergence to object loss. Use common draws and separate folds."""
import numpy as np

from summary import RAW, REPORT, CFG, load


def compare():
    cfg = load(CFG/'free.json')
    scores = load(REPORT/'bound-summary.json')
    text = ['# 先出现不同的图像码，是否就更容易丢失正确目标？', '',
            '在每个操作内，对照同一提示同一采样随机数。首次不同的位置从 1 开始，576 步都相同时记为 577。比较原模型至少命中一个目标的图像，按是否丢失至少一个原命中分组。表中为组内中位数，无样本时留空。复用提示与输出，不能按独立样本检验。本表仅作事后描述。', '',
            '|折|改动|图像码有变化 / 48|首处差异中位数|丢失组图数|丢失组首处差异|保持组图数|保持组首处差异|',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    def med(v):
        return f'{float(np.median(v)):.1f}' if len(v) else '无'
    for h in [0,1]:
        def read(key):
            a = []
            for j in [2*h,2*h+1]:
                with np.load(RAW/f't870_janus_test_fp32_{j}of4_a1'/(key+'.npz'),allow_pickle=False) as f:
                    a.append(f['codes'])
            return np.concatenate(a)
        origin = read('sham')
        assert origin.shape == (48,576)
        values = scores[str(h)+'I0.8']['arms']
        ref = np.asarray(values['sham']['values']).reshape(48,4)[:,:2]
        eligible = ref.sum(1)>0
        for arm in cfg['arms'][1:]:
            delta = read(arm) != origin
            first = np.where(delta.any(1),delta.argmax(1)+1,577)
            now = np.asarray(values[arm]['values']).reshape(48,4)[:,:2]
            lost = np.any(now < ref,1)
            keep = eligible & ~lost
            text.append(f'|{h+1}|{arm}|{sum(delta.any(1))}|{med(first)}|{lost.sum()}|{med(first[lost])}|{keep.sum()}|{med(first[keep])}|')
    (REPORT/'first-change.md').write_text('\n'.join(text)+'\n')


if __name__ == '__main__':
    compare()
