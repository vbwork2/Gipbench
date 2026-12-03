# vietnote_colab: train VietNote trên Google Colab

Thư mục này là toàn bộ những gì Colab cần để fine-tune VietNote: code, model gốc, manifest và audio. Không cần
GitHub hay token. Lệnh train giống hệt lượt chạy ở máy.

> **Chỉ để trong Drive riêng của tài khoản buiquangvinh.work. Không chia sẻ thư mục.** Phần lớn dữ liệu (ViMedCSS,
> VietSpeech, viVoice, VSS) không được phép đưa lên nền tảng khác. Quyết định ghi ở
> `configs/dataset/colab_drive_private.yaml` (01/12/2026).

## Các bước

1. Vào drive.google.com bằng tài khoản **buiquangvinh.work** → **My Drive**.
2. Kéo thả **nguyên thư mục `vietnote_colab`** vào My Drive, giữ nguyên tên.
3. Chờ upload xong mọi file `vietnote_colab-NNN.tar`. Mỗi file khoảng 1 GB.
4. Mở `vietnote_ft_colab.ipynb` bằng Google Colab.
5. Chọn **Runtime → Change runtime type → GPU** (T4 trở lên).
6. Ở ô **Tham số**:
   - Chọn `EXPERIMENT` và `SEED`.
   - Lần đầu giữ `RUN_TRAIN = False` để chỉ chạy thử 20 bước.
   - Thấy chạy thử OK thì đặt `RUN_TRAIN = True` và chạy lại ô train.
7. Kết quả nằm ở `My Drive/vietnote_colab/runs/<RUN_NAME>/`:
   - `weights/epoch-1_avg.pt` và `weights/epoch-1_model.pt`: trọng số gọn, khoảng 300 MB mỗi file.
   - `training_report.json`: số giờ audio theo nguồn, loss, môi trường Colab.
   - `train.log`

Phiên Colab mới cần chạy lại các ô giải nén và cài gói, mất khoảng 5–10 phút. Lượt train 10 giờ audio mất khoảng
12 phút trên RTX 3050, lượt 20 giờ khoảng 20 phút. Trên T4 thời gian tương đương hoặc nhanh hơn.

## Có gì trong gói

| Mục | Nội dung |
| --- | --- |
| Hỗn hợp train | `ve05w_fused` (A1, 10 giờ), `ve05w_fused_20h` (A1b, 20 giờ), `conventional_real_cs_local` (VE02 / VE03-A, 10 giờ). Mỗi hỗn hợp gồm `train.jsonl` và cut đã dựng ở máy. |
| Cấu hình | Các `configs/model/experiments/vietnote_*.yaml` dùng ba hỗn hợp trên. Danh sách nằm trong `colab_meta.json`. |
| Valid | 24 câu DataHive hội thoại, giống lượt chạy ở máy. |
| Code | Recipe Icefall của VietNote, icefall ghim commit `9c966762`, `vietnote_logged_cli.py`, `vietnote_ft_args.py`, `vietnote_colab_train.py`. |
| Model gốc | `models/vietnote78/pytorch/pretrained.pt`, `bpe.model`. |

## Mang kết quả về máy

Chép `runs/<RUN_NAME>/` về `data/work/vietnote/runs/<RUN_NAME>/`, rồi quét WiSE và sàng lọc ở máy (lệnh ở ô cuối
notebook). Nếu muốn so công bằng với các lượt ở máy, đặt tên ứng viên có hậu tố `_colab`: GPU và phiên bản torch / k2
khác nhau nên kết quả có thể lệch nhỏ.

## Thêm hỗn hợp mới

Ở máy chạy:

```
python scripts/colab/pack_vietnote_colab.py --out <thư mục vietnote_colab> --mixtures <tên mới> ...
```

Packer chỉ tạo **shard mới**. Sau đó upload các shard mới cùng `bundle_index.json` và `colab_meta.json` vào cùng thư
mục trên Drive (ghi đè hai file json).
