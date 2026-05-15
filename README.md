# Vietnamese Abstractive Text Summarization

Dự án thực hiện **abstractive text summarization** cho tin tức tiếng Việt. Với một bài báo đầu vào, mô hình tạo ra bản tóm tắt ngắn hơn, giữ lại thông tin chính và có thể diễn đạt lại bằng những câu từ mới. Khác với cách này, extractive summarization chọn nguyên văn các câu quan trọng từ bài gốc.

Dự án tập trung vào **Transformer-from-scratch**: huấn luyện các mô hình encoder–decoder từ đầu bằng PyTorch, thử nghiệm các cải tiến kiến trúc, sử dụng thông tin thực thể và giảm lặp khi sinh văn bản.

## Bài toán và quy trình

Một bản tóm tắt cần cô đọng nội dung, mạch lạc và giữ đúng những thông tin như tên người, địa điểm, tổ chức và con số. Các khó khăn thường gặp gồm bỏ sót hoặc tạo sai thực thể, lặp từ và lặp câu khi sinh văn bản.

Quy trình của dự án:

1. Tiền xử lý bài báo và bản tóm tắt: tách từ tiếng Việt, nhận diện thực thể và huấn luyện BPE tokenizer.
2. Huấn luyện mô hình encoder–decoder trên các cặp bài báo và bản tóm tắt tương ứng.
3. Sinh bản tóm tắt bằng greedy decoding; áp dụng GTF-Penalty để hạn chế lặp.
4. Đánh giá bằng ROUGE, BLEU, BERTScore, các chỉ số đa dạng và LLM-as-a-Judge.

Encoder biến đổi bài báo thành các biểu diễn ngữ cảnh. Decoder sử dụng các biểu diễn này và những token đã sinh để dự đoán token tiếp theo cho đến khi hoàn thành bản tóm tắt.

## Thành phần kiến trúc

### Transformer và Attention

Transformer sử dụng **self-attention** để mỗi token thu nhận thông tin từ các token khác trong cùng chuỗi. **Multi-head attention** thực hiện phép attention trên nhiều không gian biểu diễn, giúp mô hình học nhiều mối quan hệ khác nhau. Trong decoder, **cross-attention** cho phép các token của bản tóm tắt truy cập biểu diễn bài báo do encoder tạo ra.

Baseline Transformer sử dụng sinusoidal positional encoding, LayerNorm và hàm kích hoạt ReLU. Các cấu hình cải tiến thay thế hoặc bổ sung những thành phần dưới đây.

### RoPE, RMSNorm và SwiGLU

- **Rotary Position Embedding (RoPE)** đưa thông tin vị trí vào attention bằng cách quay các vector query và key. Điểm attention nhờ đó phản ánh vị trí tương đối giữa các token.
- **RMSNorm** chuẩn hóa vector theo căn trung bình bình phương của các phần tử, giúp ổn định quá trình huấn luyện.
- **SwiGLU** là một biến thể của feed-forward network có cơ chế gating, dùng để điều khiển thông tin đi qua lớp.

### Mamba và BiMamba

**Mamba** là một kiến trúc dựa trên state space model, xử lý chuỗi bằng cách cập nhật trạng thái có chọn lọc theo nội dung đầu vào. **BiMamba** kết hợp hai nhánh xử lý theo chiều xuôi và chiều ngược để thu nhận ngữ cảnh từ cả hai phía.

Trong các cấu hình Mamba của dự án, tầng cuối của encoder sử dụng BiMamba. Soft Prompt Mamba tính điểm gate để chọn thông tin chuyển tới decoder. Các biến thể có entity guidance bổ sung tín hiệu thực thể nhằm giúp mô hình giữ lại những token quan trọng.

### Entity guidance

**Named Entity Recognition (NER)** xác định các thực thể trong bài báo, chẳng hạn tên người, tổ chức và địa điểm. Nhãn NER được dùng trong quá trình huấn luyện:

- **Entity Gated Mamba** dùng nhãn thực thể để giám sát gate và ưu tiên giữ các token thuộc thực thể.
- **Entity Guided Hybrid Mamba** dự đoán điểm thực thể, đưa tín hiệu này vào biểu diễn token rồi xử lý bằng BiMamba.
- **Entity Guided Pure Transformer** đưa tín hiệu thực thể vào encoder Transformer và tiếp tục xử lý bằng attention.

Khi suy luận trên văn bản mới, mô hình sử dụng điểm thực thể do chính nó dự đoán.

### Weight tying, HyperSphere và Label Smoothing

- **Weight tying** chia sẻ trọng số embedding với lớp đầu ra, giúp giảm số lượng tham số và liên kết biểu diễn đầu vào với dự đoán token.
- **HyperSphere** chuẩn hóa biểu diễn và trọng số ở lớp đầu ra, sau đó dùng độ tương đồng cùng hệ số tỉ lệ có thể học để tính điểm token.
- **Label smoothing** làm mềm phân phối nhãn trong quá trình huấn luyện, giúp hạn chế việc mô hình quá tự tin vào một token duy nhất.

### GTF-Penalty

**Greedy Token Frequency Penalty (GTF-Penalty)** điều chỉnh điểm của các token đã xuất hiện trong bản tóm tắt khi greedy decoding. Mức phạt phụ thuộc vào số lần token đã được sinh và tần suất của token đó trong tập huấn luyện; token hiếm bị phạt mạnh hơn khi lặp lại. Hai hệ số `freq_penalty` và `base_penalty` được dò trên tập validation.

## Các mô hình

| Cấu hình | Mô hình | Đặc điểm chính |
|---|---|---|
| `01_baseline.yaml` | Baseline Transformer | Sinusoidal positional encoding, LayerNorm và ReLU; 6 lớp encoder và decoder. |
| `02_improved.yaml` | Improved Baseline | Thay các thành phần của baseline bằng RoPE, RMSNorm và SwiGLU. |
| `03_soft_prompt_mamba.yaml` | Soft Prompt Mamba | Dùng BiMamba và gate ở tầng cuối encoder, cùng HyperSphere output head. |
| `04_entity_gated_mamba.yaml` | Entity Gated Mamba | Bổ sung giám sát gate bằng nhãn thực thể và weight tying; 10 lớp encoder và decoder. |
| `05_hypersphere.yaml` | Transformer Hypersphere | Transformer với weight tying, HyperSphere và label smoothing; 11 lớp encoder và decoder. |
| `06_entity_gated_mamba_ls.yaml` | Entity Gated Mamba (LS) | Entity Gated Mamba kết hợp label smoothing. |
| `07_entity_guided_mamba.yaml` | Entity Guided Hybrid Mamba | Đưa tín hiệu thực thể vào biểu diễn token trước BiMamba; 10 lớp encoder và decoder. |
| `08_entity_guided_transformer.yaml` | Entity Guided Pure Transformer | Kết hợp entity guidance, attention, weight tying và HyperSphere; 11 lớp encoder và decoder. |

Các tệp cấu hình trong `configs/` kế thừa thiết lập chung từ `configs/base.yaml`. Các mô hình sử dụng `d_model = 512`, 8 attention heads, từ vựng BPE tối đa 36.000 token, độ dài đầu vào tối đa 1.024 token và độ dài bản tóm tắt tối đa 360 token. Baseline dùng `d_ff = 2048`; các biến thể cải tiến dùng `d_ff = 1365`. Cấu hình huấn luyện sử dụng AdamW, Noam scheduler với 4.000 warmup steps, dropout 0,1 và mixed precision trên CUDA.

## Dữ liệu

Bộ dữ liệu gồm các cặp bài báo và bản tóm tắt tiếng Việt. Số mẫu sau tiền xử lý:

| Tập dữ liệu | Số mẫu |
|---|---:|
| Train | 10.775 |
| Validation | 1.349 |
| Test | 1.344 |

Chuẩn bị ba tệp Parquet, mỗi tệp có hai cột `article` và `summary`:

```text
data/raw/
├── train.parquet
├── val.parquet
└── test.parquet
```

Có thể đổi đường dẫn trong các trường `data.raw_train`, `data.raw_val` và `data.raw_test`. Bước tiền xử lý dùng `underthesea` để tách từ và nhận diện thực thể, huấn luyện BPE tokenizer trên tập train, sau đó lưu dữ liệu đã mã hóa, entity mask và thống kê tần suất token trong `data/processed/`. Dữ liệu và checkpoint không được lưu trong Git.

## Cài đặt

Yêu cầu Python 3.11 trở lên. Nên dùng GPU NVIDIA với CUDA khi huấn luyện các mô hình đầy đủ. Cài các thư viện bằng `uv`:

```bash
uv sync
```

Cài thêm các thành phần tùy chọn khi cần:

```bash
# Notebook và BERTScore
uv sync --group notebook --extra bertscore

# Notebook, BERTScore và Gemini judge
uv sync --group notebook --extra bertscore --extra judge
```

Tùy chọn `--extra mamba` cài `mamba-ssm`, cần GPU NVIDIA và `nvcc`. Nếu không cài, dự án dùng phiên bản Mamba bằng PyTorch. BERTScore tải mô hình đánh giá khi chạy lần đầu.

## Chạy thí nghiệm

### Notebook

Mở [notebooks/train_and_evaluate.ipynb](notebooks/train_and_evaluate.ipynb), chọn Python kernel trong `.venv` và chạy các cell theo thứ tự. Notebook bao gồm tiền xử lý, huấn luyện, dò GTF-Penalty trên validation, dự đoán trên test, đánh giá và tóm tắt văn bản mới.

Đặt `QUICK = True` để kiểm tra nhanh quy trình; điểm ở chế độ này không dùng để so sánh chất lượng. Đặt `QUICK = False`, khởi động lại kernel và chạy lại để huấn luyện đầy đủ. Biến `CONFIGS` chọn các mô hình cần huấn luyện; dùng `ALL_CONFIGS` để chạy lần lượt cả tám mô hình.

Trên Kaggle, chọn GPU, đưa ba tệp dữ liệu vào môi trường notebook và điều chỉnh đường dẫn dữ liệu trong cấu hình hoặc notebook. Thiết lập thực nghiệm sử dụng GPU Tesla T4 16 GB.

### Dòng lệnh

Chạy các lệnh sau từ thư mục gốc của dự án. Ví dụ sử dụng Entity Guided Pure Transformer:

```bash
# 1. Tiền xử lý dữ liệu, huấn luyện tokenizer và đếm tần suất token
uv run vnsum prepare --config configs/08_entity_guided_transformer.yaml

# 2. Huấn luyện
uv run vnsum train --config configs/08_entity_guided_transformer.yaml

# Tiếp tục từ checkpoint gần nhất nếu bị gián đoạn
uv run vnsum train --config configs/08_entity_guided_transformer.yaml --resume

# 3. Dò GTF-Penalty trên tập validation
uv run vnsum tune --checkpoint runs/08_entity_guided_transformer/best.pt

# 4. Sinh dự đoán trên tập test
uv run vnsum predict --checkpoint runs/08_entity_guided_transformer/best.pt --split test

# 5. Đánh giá dự đoán
uv run vnsum evaluate runs/08_entity_guided_transformer/predictions_test.parquet
```

`predict` lưu cả kết quả greedy và kết quả có penalty. Sau khi dò trên validation, truyền các giá trị đã chọn bằng `--freq-penalty` và `--base-penalty` cho `predict` hoặc `summarize`. Nếu không truyền, chương trình dùng giá trị trong cấu hình của checkpoint.

Để tóm tắt một văn bản:

```bash
uv run vnsum summarize \
  --checkpoint runs/08_entity_guided_transformer/best.pt \
  --text "Nội dung bài báo tiếng Việt cần tóm tắt."
```

Thêm `--bertscore` vào lệnh `evaluate` sau khi cài extra tương ứng. Để dùng Gemini làm judge, cài extra `judge`, đặt biến môi trường `GEMINI_API_KEY` và chạy:

```bash
uv run vnsum judge runs/08_entity_guided_transformer/predictions_test.parquet
```

Bước này gửi bài báo và bản tóm tắt tới API Google và sử dụng hạn mức API. Xem các tùy chọn bằng `uv run vnsum <lệnh> --help`. Có thể giảm yêu cầu bộ nhớ bằng cách ghi đè cấu hình, ví dụ `--set train.batch_size=4 train.grad_accum_steps=4`.

Mỗi lần huấn luyện lưu `best.pt` theo validation loss, `last.pt` để tiếp tục huấn luyện và log TensorBoard tại `runs/<tên-mô-hình>/`.

## Đánh giá và kết quả

- **ROUGE-1 / ROUGE-2** đo mức trùng unigram và bigram với bản tóm tắt tham chiếu; **ROUGE-L** dựa trên dãy con chung dài nhất.
- **BLEU** đo độ chính xác n-gram và có hệ số phạt khi bản sinh quá ngắn.
- **BERTScore F1** đo độ tương đồng ngữ nghĩa thông qua các biểu diễn ngữ cảnh.
- **Intra-distinct** đo mức đa dạng trong từng bản tóm tắt; **Inter-distinct** đo mức đa dạng giữa các bản tóm tắt.
- **LLM-as-a-Judge** đánh giá thêm coherence, consistency, fluency và relevance.

Kết quả trên tập test với GTF-Penalty; ROUGE, BLEU và BERTScore được tính theo phần trăm:

| Mô hình | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | BERTScore F1 |
|---|---:|---:|---:|---:|---:|
| Baseline Transformer | 60,25 | 22,12 | 30,48 | 3,57 | 70,12 |
| Improved Baseline | 62,27 | 22,77 | 30,97 | 4,26 | 70,76 |
| Soft Prompt Mamba | 61,61 | 21,99 | 30,44 | 3,89 | 70,58 |
| Entity Gated Mamba | 61,50 | 21,95 | 30,85 | 3,97 | 70,34 |
| Transformer Hypersphere | 67,04 | 34,83 | 39,67 | 18,95 | 74,94 |
| Entity Gated Mamba (LS) | 60,24 | 21,15 | 30,40 | 3,69 | 69,94 |
| Entity Guided Hybrid Mamba | 67,89 | 34,61 | 38,56 | 17,04 | 74,88 |
| **Entity Guided Pure Transformer** | **68,15** | **35,96** | **40,07** | **19,94** | **75,41** |

Entity Guided Pure Transformer đạt kết quả cao nhất trong bảng theo cả năm chỉ số. GTF-Penalty cải thiện ROUGE-1 của Baseline Transformer từ **39,10 lên 60,25**, đồng thời Intra-distinct 2-gram tăng từ **0,34 lên 0,93**. Với Entity Guided Pure Transformer, ROUGE-1 tăng từ **66,74 lên 68,15**.

ROUGE mặc định của CLI giữ các ký tự tiếng Việt. Tùy chọn `--ascii-rouge` sử dụng cách xử lý ký tự có dấu của tokenizer mặc định trong `rouge_score`; hai cách tách token có thể cho điểm khác nhau.

## Cấu trúc dự án

```text
configs/                  Cấu hình chung và tám mô hình
notebooks/                Notebook huấn luyện và đánh giá
src/vnsum/
├── data/                 Tiền xử lý, NER, tokenizer và DataLoader
├── layers/               Attention, Mamba, normalization và các lớp cơ bản
├── model/                Encoder–decoder và các biến thể kiến trúc
├── training/             Huấn luyện, scheduler và checkpoint
├── decoding/             Greedy decoding và GTF-Penalty
├── evaluation/           Metrics và Gemini judge
└── cli.py                Các lệnh vnsum
tests/                    Kiểm thử
```

Chạy kiểm thử bằng `uv run pytest`.
