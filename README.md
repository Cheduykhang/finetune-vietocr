# Fine-tune VietOCR cho CCCD/CC

Train tiếp model `vgg-seq2seq` từ một file `.pth`, chấm điểm, rồi đổi sang ONNX cho service.

## Cấu trúc

```
finetune-vietocr/
├── train_vietocr.ipynb  notebook chạy trọn quy trình: kiểm tra data, train, biểu đồ, chấm, ONNX
├── train.py            train, chọn bản tốt nhất theo val
├── evaluate.py         chấm và so sánh nhiều file .pth
├── export_onnx.py      đổi .pth sang my_cnn/my_encoder/my_decoder.onnx
├── ocr_common.py       phần dùng chung
├── model/*.yml         vocab và kiến trúc (không sửa, phải khớp file .pth)
└── train_data/         chép vào đây, không đưa lên git (có thông tin CCCD thật)
    ├── train.txt  val.txt  test.txt     mỗi dòng: đường_dẫn_ảnh<TAB>nhãn
    ├── real_train/                      ảnh thật của cả train và val
    ├── synth_v2/                        ảnh giả, chỉ cho train
    ├── real_pilot/                      ảnh thật của test
    ├── real_moi/                        ảnh thật thêm ngày 29/12/2026, nằm ở cả train, val và test_moi (soát nhãn: xem_nhan.html)
    ├── synth_dan_toc/                   tên người và địa danh dân tộc giả, chỉ cho train
    ├── test_dan_toc.txt  test_doi_chung.txt   200 dòng dân tộc và 200 dòng Kinh, ảnh giả, không train
    ├── synth_iden/                      dòng đặc điểm nhận dạng giả, chỉ cho train
    └── test_moi.txt                     thẻ có trong log 23 và 29/12, không train
```

Chỉ dùng các file `train.txt`, `val.txt`, `test.txt`, `test_moi.txt`, `test_dan_toc.txt`, `test_doi_chung.txt`. Không dùng `real_train/annotation.txt`, vì nó chứa cả các dòng val.

## Cách 1: notebook

Mở `train_vietocr.ipynb`, sửa ô **1. Cấu hình** rồi chạy từ trên xuống. Xóa output trước khi commit vì có ảnh thẻ thật.

## Cách 2: dòng lệnh

```bash
python3.11 -m venv venv && source venv/bin/activate      # riêng với môi trường của service
# cài torch và thư viện theo hướng dẫn trong requirements_vietocr.txt

# 1. Xem điểm file gốc và bản finetune cũ (hai file cùng tên)
python evaluate.py --labels train_data/val.txt --weights model/vgg_seq2seq.pth model/weights/vgg_seq2seq.pth

# 2. Train từ file GỐC, không từ bản finetune cũ (thiếu VRAM thì thêm --batch-size 16)
python train.py --weights model/vgg_seq2seq.pth --out runs/lan1

# 3. So model cũ và mới trên test
python evaluate.py --weights model/weights/vgg_seq2seq.pth runs/lan1/best.pth > runs/lan1/test.txt

python evaluate.py --labels train_data/test_moi.txt --weights model/weights/vgg_seq2seq.pth runs/lan1/best.pth

# 4. Đổi sang ONNX (tự kiểm tra đọc giống .pth)
python export_onnx.py --weights runs/lan1/best.pth --out runs/lan1/onnx
```

Chỉ thay model của service khi họ tên, địa chỉ, MRZ tăng còn ngày tháng và số CCCD không giảm. Sao lưu ba file ONNX cũ trước khi thay.

## Vì sao không dùng `Trainer` của vietocr

- `ClusterRandomSampler` bỏ mọi batch không đủ `batch_size`. Với bộ này và batch 32, nó bỏ khoảng 30% train và **toàn bộ val**.
- `createDataset` bỏ dòng cuối, và cache LMDB cũ được dùng lại dù data đã đổi.
- `load_weights` bỏ qua các lớp không khớp thay vì báo lỗi.
- Bản tốt nhất được so với 0, nên có thể lưu model kém hơn model ban đầu.

`train.py` vẫn dùng đúng kiến trúc, vocab và cách tính độ rộng ảnh của vietocr.
