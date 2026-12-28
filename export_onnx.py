"""
Đổi .pth sang 3 file ONNX mà service dùng, rồi kiểm tra ONNX đọc giống hệt .pth.

    python export_onnx.py --weights runs/xxx/best.pth --out runs/xxx/onnx
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ocr_common import load_model, load_samples, model_width, recognize, to_tensor, utf8_console

PARTS = ('cnn', 'encoder', 'decoder')


class Cnn(torch.nn.Module):
    """Giống Vgg.forward() của vietocr, nhưng dùng chỉ số trục dương vì ONNX không nhận permute(-1, 0, 1)."""

    def __init__(self, vgg):
        super().__init__()
        self.vgg = vgg

    def forward(self, img):
        out = self.vgg.last_conv_1x1(self.vgg.dropout(self.vgg.features(img)))
        return out.transpose(2, 3).flatten(2).permute(2, 0, 1)


def export(model, out):
    images = torch.rand(2, 3, 32, 320)
    with torch.no_grad():
        features = model.cnn(images)
        outputs, hidden = model.transformer.encoder(features)
    token = torch.tensor([1, 1])
    axes = {'img': {0: 'batch', 3: 'width'}, 'src': {0: 'length', 1: 'batch'}, 'tgt': {0: 'batch'},
            'encoder_outputs': {0: 'length', 1: 'batch'}, 'hidden': {0: 'batch'}, 'hidden_out': {0: 'batch'},
            'output': {0: 'batch'}, 'attention': {0: 'batch'}}
    # Thứ tự input/output phải khớp translate_onnx() của service.
    jobs = {'cnn': (Cnn(model.cnn.model).eval(), (images,), ['img'], ['src']),
            'encoder': (model.transformer.encoder, (features,), ['src'], ['encoder_outputs', 'hidden']),
            'decoder': (model.transformer.decoder, (token, hidden, outputs), ['tgt', 'hidden', 'encoder_outputs'],
                        ['output', 'hidden_out', 'attention'])}
    for part, (module, inputs, names, results) in jobs.items():
        torch.onnx.export(module, inputs, str(out / f'my_{part}.onnx'), input_names=names, output_names=results,
                          dynamic_axes={n: axes[n] for n in names + results}, opset_version=17, dynamo=False)


def read_onnx(sessions, vocab, tensor, max_length=128):
    """Vòng lặp giải mã giống translate_onnx() của service."""
    cnn, encoder, decoder = sessions

    def run(session, *values):
        return session.run(None, {i.name: v for i, v in zip(session.get_inputs(), values)})

    outputs, hidden = run(encoder, run(cnn, tensor)[0])
    ids = [1]
    while ids[-1] != 2 and len(ids) <= max_length + 1:
        scores, hidden, _ = run(decoder, np.array(ids[-1:], dtype=np.int64), hidden, outputs)
        ids.append(int(scores.argmax()))
    return vocab.decode(ids).strip()


def main():
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True, help='thư mục mới, không phải thư mục model đang chạy')
    ap.add_argument('--labels', type=Path, default=Path('train_data/val.txt'), help='bộ ảnh để kiểm tra')
    args = ap.parse_args()
    if any((args.out / f'my_{part}.onnx').exists() for part in PARTS):
        raise SystemExit(f'{args.out} đã có model ONNX; chọn thư mục khác.')
    args.out.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort
    from PIL import Image

    model, vocab = load_model(args.weights, 'cpu')
    model.eval()
    samples = load_samples(args.labels, vocab)
    export(model, args.out)
    sessions = [ort.InferenceSession(str(args.out / f'my_{part}.onnx'), providers=['CPUExecutionProvider'])
                for part in PARTS]
    different = 0
    for (path, _), expected in zip(samples, recognize(model, vocab, samples, 'cpu', 'service')):
        image = Image.open(path).convert('RGB')
        text = read_onnx(sessions, vocab, to_tensor(image, model_width(image), 'service')[None].numpy())
        if text != expected:
            different += 1
            print(f'  KHÁC {path.name}: pth "{expected}" | onnx "{text}"')
    print(f'Đã lưu {", ".join(f"my_{p}.onnx" for p in PARTS)} vào {args.out}; '
          f'{len(samples) - different}/{len(samples)} dòng đọc giống .pth.')
    if different:
        raise SystemExit('ONNX không khớp .pth, đừng đưa lên service.')


if __name__ == '__main__':
    main()
