"""Phần dùng chung cho train.py, evaluate.py và export_onnx.py."""
import io
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset
from vietocr.model.transformerocr import VietOCR
from vietocr.model.vocab import Vocab
from vietocr.tool.translate import resize, translate

ROOT = Path(__file__).resolve().parent
SIZE = (32, 32, 512)  # cao, rộng tối thiểu, rộng tối đa; phải giống service
PAD, MASK = 0, 3
GROUPS = {'name': 'họ tên', 'res': 'địa chỉ', 'origin': 'địa chỉ', 'birth': 'địa chỉ', 'address': 'địa chỉ',
          'mrz1': 'MRZ', 'mrz2': 'MRZ', 'mrz3': 'MRZ', 'dob': 'ngày tháng', 'expiry': 'ngày tháng',
          'issue': 'ngày tháng', 'date': 'ngày tháng', 'id': 'số CCCD', 'iden': 'nhận dạng',
          'ethnic': 'họ tên', 'highland': 'địa chỉ'}


def utf8_console():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', line_buffering=True)


# ---------------------------------------------------------------- model

def load_model(weights, device):
    """Dựng model theo model/*.yml rồi nạp trọng số. Lệch vocab hay kiến trúc thì báo lỗi, không bỏ qua."""
    config = yaml.safe_load((ROOT / 'model/base.yml').read_text(encoding='utf-8'))
    config.update(yaml.safe_load((ROOT / 'model/vgg-seq2seq.yml').read_text(encoding='utf-8')))
    vocab = Vocab(config['vocab'])
    # pretrained=False: không tải trọng số ImageNet, vì sẽ bị ghi đè ngay sau đó.
    model = VietOCR(len(vocab), config['backbone'], {**config['cnn'], 'pretrained': False},
                    config['transformer'], config['seq_modeling'])
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state.get('state_dict', state), strict=True)
    return model.to(device), vocab


# ---------------------------------------------------------------- data

def load_samples(path, vocab):
    """Đọc file `ảnh<TAB>nhãn` (đường dẫn tính từ thư mục chứa file). Có dòng hỏng thì dừng và liệt kê."""
    path, samples, errors = Path(path), [], []
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        name, _, text = line.partition('\t')
        text = unicodedata.normalize('NFC', text.strip())
        unknown = set(text) - set(vocab.chars)
        if not text:
            errors.append(f'dòng {number}: thiếu nhãn')
        elif unknown:
            errors.append(f'dòng {number}: ký tự ngoài vocab {sorted(unknown)}')
        elif not (path.parent / name).is_file():
            errors.append(f'dòng {number}: không thấy ảnh {name}')
        else:
            samples.append((path.parent / name, text))
    if errors:
        sys.exit(f'{path} có {len(errors)} dòng lỗi:\n  ' + '\n  '.join(errors[:20]))
    if not samples:
        sys.exit(f'{path} không có dòng nào.')
    return samples


def field_of(path):
    """real: '209_mrz1', '012_res_a'; giả: 'train_0000001_name'."""
    parts = path.stem.split('_')
    return GROUPS.get(parts[2 if parts[0] in ('train', 'val') else 1], 'khác')


def model_width(image):
    return resize(*image.size, *SIZE)[0]


def to_tensor(image, width, mode):
    """mode 'service': BGR + cv2 như service đang chạy. mode 'pil': RGB + PIL như VietOCR gốc."""
    if mode == 'service':
        pixels = cv2.resize(np.asarray(image)[:, :, ::-1], (width, SIZE[0]), interpolation=cv2.INTER_LANCZOS4)
    else:
        pixels = np.asarray(image.resize((width, SIZE[0]), Image.Resampling.LANCZOS))
    return torch.from_numpy(pixels.transpose(2, 0, 1).astype(np.float32) / 255)


def augment(image):
    """Biến đổi nhẹ giống ảnh chụp thẻ: lệch sáng, ngả màu, mờ, nén, nghiêng. Chỉ dùng `random` để an toàn với worker."""
    r = random.random
    if r() < 0.4:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.25))
    if r() < 0.4:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.65, 1.3))
    if r() < 0.3:
        gain = np.array([random.uniform(0.85, 1.15) for _ in range(3)])
        image = Image.fromarray(np.clip(np.asarray(image) * gain, 0, 255).astype(np.uint8))
    w, h = image.size
    if r() < 0.4:  # nghiêng/méo nhẹ, và xê dịch mép như khung YOLO không khít
        dx, dy = 0.06 * h, 0.06 * h
        corners = [(0, 0), (w, 0), (w, h), (0, h)]
        src = np.float32([(x + random.uniform(-dx, dx), y + random.uniform(-dy, dy)) for x, y in corners])
        matrix = cv2.getPerspectiveTransform(src, np.float32(corners))
        image = Image.fromarray(cv2.warpPerspective(np.asarray(image), matrix, (w, h), flags=cv2.INTER_LINEAR,
                                                    borderMode=cv2.BORDER_REPLICATE))
    if r() < 0.25 and h > 24:  # ảnh chụp xa
        scale = random.uniform(max(0.4, 18 / h), 0.9)
        image = image.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.Resampling.BILINEAR)
    if r() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.2, 0.025 * image.height + 0.2)))
    if r() < 0.25:
        buffer = io.BytesIO()
        image.save(buffer, 'JPEG', quality=random.randint(35, 90))
        image = Image.open(buffer).convert('RGB')
    return image


class LineBatches(Dataset):
    """Mỗi phần tử là cả một batch, chỉ số là danh sách dòng (xem make_batches)."""

    def __init__(self, samples, vocab, image_aug=True, masked=0.05):
        self.samples, self.vocab, self.image_aug, self.masked = samples, vocab, image_aug, masked

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, indices):
        images = [Image.open(self.samples[i][0]).convert('RGB') for i in indices]
        width = max(model_width(im) for im in images)
        if self.image_aug:
            images = [augment(im) for im in images]
        # Trộn hai cách tiền xử lý để model đọc tốt cả ở service hiện tại lẫn khi chuyển sang RGB + PIL.
        tensors = [to_tensor(im, width, random.choice(('service', 'pil'))) for im in images]
        words = [self.vocab.encode(self.samples[i][1]) for i in indices]
        tokens = torch.full((len(words), max(map(len, words))), PAD)
        for row, word in zip(tokens, words):
            row[:len(word)] = torch.tensor(word)
        target = tokens[:, 1:]
        inputs = tokens[:, :-1].clone()
        inputs[(torch.rand(inputs.shape) < self.masked) & (inputs > MASK)] = MASK
        return torch.stack(tensors), inputs.T, target


def make_batches(widths, batch_size, rng, max_stretch=1.15):
    """
    Gom ảnh rộng gần bằng nhau thành batch. Mọi dòng đều được dùng đúng một lần mỗi vòng, khác với
    ClusterRandomSampler của vietocr: nó bỏ mọi batch không đủ batch_size nên bộ nhỏ mất rất nhiều dòng.
    """
    order = sorted(range(len(widths)), key=lambda i: (widths[i], rng.random()))
    batches, batch = [], []
    for i in order:
        if batch and (len(batch) == batch_size or widths[i] > max_stretch * widths[batch[0]]):
            batches.append(batch)
            batch = []
        batch.append(i)
    batches.append(batch)
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------- chấm điểm

def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def recognize(model, vocab, samples, device, mode, batch_size=32):
    """Đọc mọi dòng, mỗi ảnh đúng độ rộng của nó như lúc chạy thật."""
    groups, texts = defaultdict(list), [''] * len(samples)
    images = [Image.open(path).convert('RGB') for path, _ in samples]
    for i, image in enumerate(images):
        groups[model_width(image)].append(i)
    was_training = model.training
    model.eval()
    for width, members in groups.items():
        for k in range(0, len(members), batch_size):
            part = members[k:k + batch_size]
            batch = torch.stack([to_tensor(images[i], width, mode) for i in part]).to(device)
            for i, ids in zip(part, translate(batch, model)[0].tolist()):
                texts[i] = unicodedata.normalize('NFC', vocab.decode(ids).strip())
    model.train(was_training)
    return texts


def score(samples, texts):
    """{nhóm trường: (số dòng đúng, số dòng, ký tự sai, số ký tự)}; khóa 'tất cả' là tổng."""
    result = defaultdict(lambda: [0, 0, 0, 0])
    for (path, truth), text in zip(samples, texts):
        for key in ('tất cả', field_of(path)):
            for slot, value in enumerate((text == truth, 1, edit_distance(text, truth), len(truth))):
                result[key][slot] += value
    return {key: tuple(value) for key, value in result.items()}


def summary(scores):
    right, lines, wrong_chars, chars = scores['tất cả']
    return f'đúng {right}/{lines} dòng ({right / lines:.1%}), ký tự sai {wrong_chars / chars:.2%}'


def print_table(columns):
    """columns: {tên cột: kết quả của score()}."""
    fields = ['họ tên', 'địa chỉ', 'MRZ', 'ngày tháng', 'số CCCD', 'nhận dạng', 'khác', 'tất cả']
    width = max(24, *(len(name) + 2 for name in columns))
    print(f"{'Trường':<12}" + ''.join(f'{name:>{width}}' for name in columns))
    for field in fields:
        cells = []
        for scores in columns.values():
            if field in scores:
                right, lines, wrong_chars, chars = scores[field]
                cells.append(f'{right}/{lines} ({wrong_chars / chars:.2%} ký tự)')
        if cells:
            print(f'{field:<12}' + ''.join(f'{cell:>{width}}' for cell in cells))
