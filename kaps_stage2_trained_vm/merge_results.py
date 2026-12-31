# -*- coding: utf-8 -*-
"""
在本機把 VM 的 results.tar 合併到 05_實驗程式碼/results_kaps_stage2_trained。
  python merge_results.py results.tar
每個 checkpoint 一個資料夾，所以合併就是複製。先檢查 SHA-256；
已存在且內容相同就跳過，內容不同就停止，不覆蓋。可以分批合併。
"""
import hashlib
import json
import sys
import tarfile
from pathlib import Path


def merge(tar, dest):
    new = same = 0
    with tarfile.open(tar) as t:
        read = lambda n: t.extractfile(n).read()
        sums = json.loads(read('SHA256.json'))
        runs, extra = {}, []
        for name in sums:
            assert not name.startswith('/') and '..' not in name.split('/'), name
            p = name.split('/')
            (runs.setdefault('/'.join(p[:2]), []) if len(p) == 3 else extra).append(name)
        for n in list(sums):                                     # 全部檢查完才開始寫
            assert hashlib.sha256(read(n)).hexdigest() == sums[n], f'檔案損壞：{n}'
        for files in runs.values():
            for n in files:
                if (dest / n).exists() and hashlib.sha256((dest / n).read_bytes()).hexdigest() != sums[n]:
                    sys.exit(f'已有不同的結果，不覆蓋：{dest / n}')
        for files in runs.values():
            for n in sorted(files, key=lambda x: x.endswith('meta.json')):   # meta.json 最後寫
                if (dest / n).exists():
                    same += 1
                    continue
                (dest / n).parent.mkdir(parents=True, exist_ok=True)
                (dest / n).write_bytes(read(n))
                new += 1
        for n in extra:                                          # 記錄與 VM 上的報告，另外放，供對照
            f = dest / '_vm' / n
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(read(n))
    return len(runs), new, same


if __name__ == '__main__':
    d = Path(__file__).resolve().parent.parent / 'results_kaps_stage2_trained'
    r, n, s = merge(sys.argv[1], d)
    print(f'{r} 個 checkpoint：新增 {n} 個檔案，{s} 個已存在且相同。目前共 '
          f'{len(list(d.glob("*_*pct/seed_*/meta.json")))}/90 → {d}')
