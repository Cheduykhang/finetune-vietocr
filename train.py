"""
Fine-tune VietOCR vgg-seq2seq trên train_data (train.txt, val.txt).

    python train.py --weights model/vgg_seq2seq.pth

Kết quả nằm trong runs/<thời gian>/: best.pth, train.log, args.json. File --weights không bị sửa.
Không đụng tới test.txt; chấm test bằng evaluate.py sau khi train xong.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader

from ocr_common import (LineBatches, PAD, load_model, load_samples, make_batches, model_width, print_table, recognize,
                        score, summary, utf8_console)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, default=Path('model/vgg_seq2seq.pth'),
                    help='file .pth để train tiếp, mặc định là file GỐC của VietOCR')
    ap.add_argument('--data', type=Path, default=Path('train_data'), help='thư mục chứa train.txt và val.txt')
    ap.add_argument('--out', type=Path, help='thư mục kết quả, mặc định runs/<thời gian>')
    ap.add_argument('--iters', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=32, help='giảm xuống 16 hoặc 8 nếu thiếu VRAM')
    ap.add_argument('--lr', type=float, default=1e-4, help='learning rate cao nhất')
    ap.add_argument('--valid-every', type=int, default=200)
    ap.add_argument('--patience', type=int, default=10, help='dừng sau số lần chấm val liên tiếp không tốt hơn')
    ap.add_argument('--preprocess', choices=('service', 'pil'), default='service',
                    help='cách tiền xử lý khi chấm val: service = BGR + cv2 như đang chạy, pil = RGB + PIL')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    return ap.parse_args()


def freeze_batchnorm(model):
    """Batch nhỏ làm thống kê BatchNorm nhiễu, nên giữ thống kê của model cũ."""
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()


def batch_loader(dataset, widths, args):
    """Đủ args.iters batch, nối nhiều vòng lại để worker chỉ phải khởi động một lần."""
    rng, batches = random.Random(args.seed), []
    while len(batches) < args.iters:
        batches += make_batches(widths, args.batch_size, rng)
    return DataLoader(dataset, sampler=batches[:args.iters], batch_size=None, num_workers=args.workers,
                      pin_memory=args.device.startswith('cuda'))


def main():
    utf8_console()
    args = parse_args()
    out = args.out or Path('runs') / time.strftime('%Y%m%d_%H%M%S')
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} đã có file; chọn --out khác.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    model, vocab = load_model(args.weights, args.device)
    train, val = (load_samples(args.data / name, vocab) for name in ('train.txt', 'val.txt'))
    shared = {p for p, _ in train} & {p for p, _ in val}
    if shared:
        raise SystemExit(f'{len(shared)} ảnh nằm trong cả train.txt và val.txt, ví dụ {next(iter(shared))}')

    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(args), default=str, ensure_ascii=False, indent=2), encoding='utf-8')
    log_file = open(out / 'train.log', 'w', encoding='utf-8', buffering=1)

    def log(message):
        print(message)
        log_file.write(message + '\n')

    def validate():
        return score(val, recognize(model, vocab, val, args.device, args.preprocess))

    def rank(scores):  # nhiều dòng đúng hơn; bằng nhau thì ít ký tự sai hơn
        return scores['tất cả'][0], -scores['tất cả'][2]

    widths = [model_width(Image.open(path)) for path, _ in train]
    steps = len(make_batches(widths, args.batch_size, random.Random(0)))
    log(f'train {len(train)} dòng, val {len(val)} dòng, {steps} batch mỗi vòng, '
        f'{args.iters} iter = {args.iters / steps:.0f} vòng, thiết bị {args.device}')
    before = best = validate()
    best_iter, stale = 0, 0
    log(f'iter     0 | val {summary(before)}  <- model cũ')

    optimizer = torch.optim.AdamW(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.iters, pct_start=0.1)
    model.train()
    freeze_batchnorm(model)
    losses, start = [], time.time()
    for step, batch in enumerate(batch_loader(LineBatches(train, vocab), widths, args), 1):
        images, inputs, target = (t.to(args.device, non_blocking=True) for t in batch)
        logits = model(images, inputs, None)
        loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=PAD, label_smoothing=0.1)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

        if step % args.valid_every == 0 or step == args.iters:
            scores = validate()
            freeze_batchnorm(model)
            better = rank(scores) > rank(best)
            if better:
                best, best_iter, stale = scores, step, 0
                torch.save(model.state_dict(), out / 'best.pth')
            else:
                stale += 1
            log(f'iter {step:5d} | loss {np.mean(losses):.3f} | val {summary(scores)} | '
                f"{(time.time() - start) / 60:.1f} phút{'  <- tốt nhất, đã lưu' if better else ''}")
            losses = []
            if stale >= args.patience:
                log(f'Dừng sớm: {stale} lần chấm val liên tiếp không tốt hơn.')
                break

    if not best_iter:
        log('Không có bản nào tốt hơn model cũ trên val, nên không lưu best.pth.')
        return
    log(f'\nBản tốt nhất: iter {best_iter}, lưu tại {out / "best.pth"}')
    print_table({'val, model cũ': before, 'val, model mới': best})
    print(f'\nChấm trên test:\n  python evaluate.py --weights {args.weights} {out / "best.pth"}')


if __name__ == '__main__':
    main()
