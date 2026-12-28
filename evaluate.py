"""
Chấm một hoặc nhiều file .pth trên cùng một bộ nhãn, so sánh theo từng trường.

    python evaluate.py --weights cu.pth runs/xxx/best.pth                    # chấm test.txt
    python evaluate.py --weights a.pth b.pth --labels train_data/val.txt     # chọn file để train tiếp
"""
import argparse
from pathlib import Path

import torch

from ocr_common import load_model, load_samples, print_table, recognize, score, utf8_console


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, nargs='+', required=True)
    ap.add_argument('--labels', type=Path, default=Path('train_data/test.txt'))
    ap.add_argument('--preprocess', choices=('service', 'pil'), default='service',
                    help='service = BGR + cv2 như đang chạy, pil = RGB + PIL')
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    names = [f'[{i}]' for i in range(1, len(args.weights) + 1)]
    texts = []
    for name, weights in zip(names, args.weights):
        model, vocab = load_model(weights, args.device)
        samples = load_samples(args.labels, vocab)
        texts.append(recognize(model, vocab, samples, args.device, args.preprocess))
        print(f'{name} {weights}')
    print(f'{args.labels}: {len(samples)} dòng, tiền xử lý {args.preprocess}\n')
    print_table({name: score(samples, t) for name, t in zip(names, texts)})

    print('\nDòng có ít nhất một model đọc sai')
    for (path, truth), *read in zip(samples, *texts):
        if any(text != truth for text in read):
            print(f'  {path.name}\n    nhãn: {truth}')
            for name, text in zip(names, read):
                print(f"    {name} {'ok' if text == truth else 'SAI ' + text}")


if __name__ == '__main__':
    main()
