# CO5087 · Phân loại chủ đề tin tức tiếng Việt

Bài tập lớn môn **Cách tiếp cận hiện đại trong xử lý ngôn ngữ tự nhiên**, Khoa Khoa học và Kỹ thuật Máy tính, Trường Đại học Bách khoa – ĐHQG TP.HCM.

**Sinh viên** Đặng Nguyễn Tấn Tài · **MSSV** 2570357 · **Lớp** CH01 · **Học kỳ** 261 (2026–2027)

**Giảng viên** Nguyễn Đức Dũng

[Báo cáo PDF](report/DangNguyenTanTai_2570357_CO5087.pdf) · [Mã nguồn LaTeX](report/source_latex/main.tex) · [Kết quả thực nghiệm](result/) · [Chạy ứng dụng](#chạy-ứng-dụng-docker)

Dự án dự đoán một trong 20 chuyên mục VietNamNet từ tiêu đề và nội dung bài viết. Báo cáo so sánh bốn phương pháp trên cùng **29.995 bài kiểm tra**. PhoBERT đạt **Macro-F1 87,22%** và **Accuracy 91,08%**, cao nhất trong bốn cấu hình được chọn. Linear SVM đạt **85,33% Macro-F1** và có thời gian fit thấp trong phép đo CPU. Phân tích ở lớp hiếm cho kết quả khác bảng xếp hạng tổng thể. Ứng dụng đi kèm dùng PhoBERT để đề xuất nhãn và lưu quyết định của người biên tập.

## Bài toán và thiết kế đánh giá

Nhãn tham chiếu là chuyên mục xuất bản của từng bài. URL và thông tin chuyên mục trên bài phục vụ xác minh nhãn. Mô hình chỉ nhận văn bản. Báo cáo tập trung vào ba câu hỏi: chất lượng tổng thể trên cùng tập kiểm tra, chi phí tính toán trong từng môi trường, và hành vi ở chuyên mục ít bài hoặc có nội dung giao thoa.

[Notebook dữ liệu](Dataset_VietNamNet.ipynb) thu thập **205.463 lượt URL** từ 20 chuyên mục và gộp thành **204.280 URL duy nhất**. Quy trình đọc bằng chứng chuyên mục trên trang bài, quy mục con về mục cha khi có quy tắc và chuyển bài về chuyên mục đã xác minh. Kết quả có **199.463 bài giữ ở mục nguồn** và **874 bài chuyển mục**. Có 3.866 URL ngoài hệ thống chuyên mục, 76 URL không đạt sau các lượt thử lại, và một yêu cầu trùng URL canonical được gộp.

Từ **200.337 bài sạch theo URL**, dự án loại 8 dòng thuộc nhóm văn bản có nhãn mâu thuẫn và 364 dòng trùng nội dung cùng nhãn. Tập cuối có **199.965 bài**, chia phân tầng theo chuyên mục với seed 42.

| Tập | Số bài | Vai trò |
| --- | ---: | --- |
| Train | 139.975 | Học mô hình, từ vựng, IDF và trọng số lớp khi áp dụng |
| Validation | 29.995 | Chọn cấu hình hoặc checkpoint, khớp tham số hiệu chỉnh |
| Test | 29.995 | Đánh giá sau khi cố định các lựa chọn |

Các mảng chỉ số chia tập và thứ tự URL/nhãn test được đối chiếu giữa bốn mô hình. Chín phép kiểm tra giao nhau theo URL, văn bản thô và văn bản chuẩn hóa trên ba cặp tập đều cho kết quả bằng 0 với tiêu chí trùng khớp chính xác. Phân bố nhãn giữ tự nhiên. Lớp Kinh doanh có 12.643 bài trong tập cuối, còn Nông thôn mới có 969 bài. Vì vậy, **Macro-F1** là chỉ số chính để mỗi lớp có trọng số ngang nhau. Accuracy và Weighted-F1 bổ sung góc nhìn theo số mẫu.

## Cách tiếp cận

Chuỗi xử lý chung ghép tiêu đề với nội dung, chuyển chữ thường, bỏ dấu câu và chuỗi chữ số, phân đoạn từ tiếng Việt bằng PyVi rồi thu gọn khoảng trắng. Việc khử trùng và chia tập diễn ra trước khi tạo biểu diễn riêng của từng mô hình.

| Phương pháp | Biểu diễn và cấu hình được chọn |
| --- | --- |
| [Linear SVM](SVM_Classification.ipynb) | TF–IDF unigram + bigram trên toàn văn, bỏ từ dừng và lặp tiêu đề ba lần. LinearSVC dùng squared hinge, điều chuẩn L2, `C = 0,5` và trọng số lớp balanced. |
| [Logistic Regression](Logistic_Regression.ipynb) | Cùng kiểu đầu vào TF–IDF. Logistic đa lớp dùng L-BFGS, điều chuẩn L2, `C = 3,0` và trọng số lớp balanced. |
| [BiLSTM](LSTM_Classification.ipynb) | Từ vựng học từ train, tối đa 50.000 từ; embedding 200 chiều học từ đầu; LSTM hai chiều với hidden size 128 mỗi hướng. Cấu hình chọn giữ tối đa 512 từ, dùng Head–Tail và trọng số lớp lũy thừa 0,5. |
| [PhoBERT-base-v2](PhoBERT_Classification.ipynb) | Giữ từ dừng và tiêu đề một lần, dùng BPE sau PyVi. Với chuỗi dài, giữ 127 subword đầu và 127 cuối, cộng hai token đặc biệt thành 256 vị trí. Fine-tune toàn bộ backbone và đầu phân loại 20 nhãn. |

SVM và Logistic Regression xét 12 cấu hình mỗi mô hình. BiLSTM xét ba cấu hình. PhoBERT dùng weighted cross-entropy với trọng số tính từ train, AdamW, learning rate `2e-5` và batch hiệu dụng 64. Lượt thực nghiệm chạy 7 epoch trên RTX A3000 Laptop 12 GB. Macro-F1 validation cao nhất ở epoch 7, còn validation loss thấp nhất ở epoch 3. Checkpoint dùng trong báo cáo được chọn theo Macro-F1.

Khảo sát BPE trên 1.000 bài cho thấy **85,4%** vượt giới hạn 256 vị trí. Head–Tail giữ trung bình **56,32%** subword nội dung trong mẫu này. Giới hạn 512 từ của BiLSTM giữ trung bình **87,13%** từ trên tập dữ liệu cuối. Hai tỷ lệ dùng đơn vị và phạm vi đo khác nhau.

## Kết quả thực nghiệm

Bảng so sánh chính dùng **argmax điểm số** trên cùng 29.995 bài test. Hệ số điều chỉnh theo lớp của PhoBERT được đánh giá riêng ở phần triển khai.

| Mô hình | Accuracy | Macro-F1 | Weighted-F1 | Số bài đúng |
| --- | ---: | ---: | ---: | ---: |
| Linear SVM | 89,9150% | 85,3308% | 89,8771% | 26.970 |
| Logistic Regression | 89,0615% | 84,9797% | 89,0983% | 26.714 |
| BiLSTM | 88,6648% | 84,5995% | 88,7105% | 26.595 |
| PhoBERT | **91,0818%** | **87,2191%** | **91,1176%** | **27.320** |

PhoBERT hơn SVM **1,89 điểm phần trăm Macro-F1**, với khoảng tin cậy bootstrap ghép cặp 95% từ **1,20 đến 2,58 điểm phần trăm**. Khoảng chênh lệch SVM–Logistic Regression và Logistic Regression–BiLSTM đều chứa 0. Bootstrap lấy mẫu lại bài test theo cặp với dự đoán đã cố định, vì vậy kết quả mô tả bất định lấy mẫu test. Cả bốn mô hình cùng đúng ở **24.677 bài** và cùng sai ở **1.251 bài**. Các lỗi chung tập trung một phần ở chuyên mục có ranh giới biên tập giao thoa, chẳng hạn Nội dung chuyên đề, Kinh doanh và Đời sống.

| Trên 146 bài test thuộc lớp Nông thôn mới | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Linear SVM | 45,54% | 34,93% | 39,53% |
| Logistic Regression | 41,24% | 54,79% | 47,06% |
| BiLSTM | 39,91% | 60,96% | 48,24% |
| PhoBERT | 42,35% | 49,32% | 45,57% |

BiLSTM nhận ra nhiều bài Nông thôn mới hơn PhoBERT, đồng thời có precision thấp hơn. Đây là ví dụ cho thấy chất lượng ở lớp hiếm cần đọc cùng cả precision, recall và số mẫu. [Ma trận PhoBERT](result/figures/evaluation/confusion_before_normalized.png) và các tệp `per_class_metrics.csv` của [SVM](result/svm/evaluation/per_class_metrics.csv), [Logistic Regression](result/logistic/evaluation/per_class_metrics.csv) và [BiLSTM](result/lstm/evaluation/per_class_metrics.csv) cho phép xem đủ 20 lớp.

| Mô hình | Thiết bị | Fit cấu hình được chọn | Tìm cấu hình |
| --- | --- | ---: | ---: |
| Linear SVM | CPU | 27,32 giây | 758,25 giây |
| Logistic Regression | CPU | 239,53 giây | 2.370,25 giây |
| BiLSTM | GPU | 1.779,43 giây | 4.473,37 giây |
| PhoBERT | GPU | 12.429,91 giây | — |

Thời gian trên thuộc từng quy trình đo. Các số fit và tìm cấu hình có phạm vi riêng, và thiết bị giữa các mô hình khác nhau. Báo cáo chưa có phép đo độ trễ từ văn bản đến nhãn dưới cùng điều kiện phục vụ.

## Hiệu chỉnh xác suất và ứng dụng

PhoBERT dùng temperature **T = 1,45511457**, fit trên validation. Sau temperature scaling, NLL test giảm từ **0,383892 xuống 0,322030**, còn ECE với 15 khoảng xác suất giảm từ **0,060291 xuống 0,025071**. Các giá trị này đo xác suất cực đại của `p = softmax(z / T)`. Temperature dương giữ nguyên thứ tự logits.

Ứng dụng dùng thêm hệ số dương `τ` theo lớp để xếp hạng bằng `p / τ`. Các hệ số được chọn bằng validation và có thể đổi nhãn. Trên test, bước này sửa đúng 112 bài và đổi thành sai 99 bài, tăng ròng 13 bài đúng. Accuracy đạt **91,1252%**, Macro-F1 **87,2529%** và Weighted-F1 **91,1450%**. Dashboard hiển thị xác suất `p` của nhãn cuối và margin từ điểm quyết định. Giá trị ECE trước hệ số lớp mô tả phân bố đã temperature scaling.

Ở cấu hình minh họa, confidence từ **0,75** vào nhóm tự động duyệt, từ **0,68 đến dưới 0,75** vào hàng rà soát, và dưới **0,68** chuyển xử lý. Trong mô phỏng ngoại tuyến ở ngưỡng 0,75, **27.644 bài** được giữ, tương đương **92,16%** test, với Accuracy **94,55%** trong nhóm này. [Kết quả hiệu chỉnh](result/evaluation/metrics.json) · [Đường bao phủ và Accuracy](result/figures/evaluation/coverage_accuracy.png)

Ứng dụng gồm React/TypeScript, API FastAPI, dịch vụ PhoBERT qua gRPC, worker Dramatiq, PostgreSQL và Redis. Editor nhập bài, xem nhãn ứng viên rồi duyệt, sửa nhãn hoặc chuyển xử lý. Admin quản lý ngưỡng và tài khoản. Data Scientist xem phiên bản mô hình, monitoring và Dataset Lab. Phản hồi gắn với đúng bản dự đoán. Số liệu monitoring lấy từ các bài có phản hồi trong hệ thống, còn các chỉ số trong bảng báo cáo lấy từ tập test độc lập.

## Kết luận và giới hạn

Kết quả ủng hộ PhoBERT cho cấu hình ưu tiên Macro-F1 trong thực nghiệm này. SVM là đối chứng đáng cân nhắc khi chi phí huấn luyện CPU quan trọng. Kết quả lớp hiếm, lỗi chung và biến động trước/sau hiệu chỉnh cung cấp thêm căn cứ để đọc kết quả tổng hợp.

Dữ liệu đến từ một nguồn báo và một lần chia với seed cố định. Kết quả chưa đo tin đến sau, nguồn khác, bài gần trùng hoặc độ biến thiên qua các lần huấn luyện. Bốn phương pháp khác nhau về dữ liệu tiền huấn luyện, cách xử lý từ dừng và tiêu đề, lượng văn bản giữ lại và ngân sách tìm cấu hình. Chênh lệch phản ánh cả quy trình, nên chưa xác định được tác động riêng của từng lựa chọn.

## Kết quả và cấu trúc kho mã

| Đường dẫn | Có gì bên trong |
| --- | --- |
| [Báo cáo PDF](report/DangNguyenTanTai_2570357_CO5087.pdf) và [nguồn LaTeX](report/source_latex/) | Báo cáo hoàn chỉnh, bảng, hình, tài liệu tham khảo và hai phụ lục về kiểm chứng và ứng dụng |
| [`result/evaluation/`](result/evaluation/) và [`result/figures/`](result/figures/) | Audit dữ liệu, lịch sử huấn luyện, chỉ số, dự đoán, logits, ma trận và đồ thị đánh giá PhoBERT |
| [`result/svm/`](result/svm/), [`result/logistic/`](result/logistic/), [`result/lstm/`](result/lstm/) | Kết quả từng đối chứng, gồm cấu hình được chọn, score/dự đoán test, metric theo lớp và biểu đồ |
| [`dataset/data_URLs_meta.json`](dataset/data_URLs_meta.json) | Thống kê snapshot và quyết định làm sạch URL |
| [`model/`](model/) và [`artifact_manifest.json`](artifact_manifest.json) | Tokenizer, cấu hình, taxonomy, tham số hiệu chỉnh và danh mục artifact của lượt thực nghiệm |
| [`nlp/`](nlp/) và [`app/`](app/) | Mã suy luận, giao diện, dịch vụ API/model/worker, Compose và bản sao lưu demo |
| [`resources/`](resources/) | Danh sách từ dừng dùng cho hai phương pháp TF–IDF |

Năm notebook giữ output của lượt thực nghiệm. Có thể đọc báo cáo, hình và kết quả đánh giá ngay sau khi clone. Kho Git lưu score và dự đoán trên tập test. Corpus Parquet, ba danh sách URL đầy đủ, trọng số, pipeline `.joblib`, cache và `result/evaluation/article_metadata.parquet` được lưu ngoài Git. Manifest mô tả bộ artifact gốc, bao gồm các tệp lớn nằm ngoài bản clone. Bản PDF để nộp là `report/DangNguyenTanTai_2570357_CO5087.pdf`.

## Tái hiện thực nghiệm

```powershell
git clone https://github.com/dangtai111325/CO5087.git
cd CO5087
python -m pip install -r requirements-notebook.txt
python -m jupyterlab
```

Chọn kernel Python 3.14. Môi trường ghi trong báo cáo dùng Python 3.14.7, PyTorch 2.11.0+cu128, CUDA 12.8, Transformers 5.17.0, scikit-learn 1.9.1 và PyVi 0.1.1. Cài PyTorch phù hợp với GPU theo hướng dẫn của dự án trước khi huấn luyện PhoBERT hoặc BiLSTM. SVM và Logistic Regression chạy CPU. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

1. Chạy toàn bộ [`Dataset_VietNamNet.ipynb`](Dataset_VietNamNet.ipynb) để tạo 20 Parquet trong `dataset/`, hoặc dùng đúng snapshot nếu đã lưu riêng. Thu thập lại cần Internet và có thể đổi tập bài thu được.
2. Chạy độc lập từng notebook mô hình từ thư mục gốc với cùng corpus. Để huấn luyện từ đầu, chọn `fresh`. `evaluate` dùng artifact tương thích đã có. PhoBERT và BiLSTM còn hỗ trợ `continue`, nạp trọng số đầu vào và khởi tạo lại optimizer cùng lịch learning rate.
3. Kiểm tra số mẫu, phép chia và kết quả trong `result/`. Các notebook tạo lại cache khi cần và có thể cập nhật kết quả, gói model, manifest cùng hình dùng trong báo cáo.

## Chạy ứng dụng Docker

Cần Docker có Compose và gói PhoBERT đủ file trong `model/`. Dùng checkpoint đã lưu riêng hoặc tạo bằng notebook. Gói của báo cáo có SHA-256 trọng số dưới đây. Với checkpoint huấn luyện mới, dùng cấu hình và [active manifest](app/artifacts/active.json) được notebook xuất cho chính lượt đó.

```text
607f3240935fa1a977d37555f2dc980f68645dcad1da0578ff3b036aa060deb4
```

Từ thư mục gốc:

```powershell
docker compose -f app/compose.yaml up --build -d --wait
docker compose -f app/compose.yaml ps
```

Mở [giao diện](http://localhost:5173) hoặc [OpenAPI](http://localhost:8000/docs). Cấu hình Compose dành cho minh họa trên máy cục bộ. [Tệp cấu hình mẫu](app/.env.example) liệt kê các cổng và biến môi trường.

| Vai trò demo | Email |
| --- | --- |
| Editor | `editor@vnn-lab.edu.vn` |
| Admin | `admin@vnn-lab.edu.vn` |
| Data Scientist | `scientist@vnn-lab.edu.vn` |
| Editor hàng Giáo dục | `education-editor@vnn-lab.edu.vn` |

Mật khẩu chung của các tài khoản **minh họa cục bộ** là `vnn-password`. Có thể nạp [snapshot demo](app/demo/postgres.backup) chứa 32 bài, 32 dự đoán và 10 phản hồi minh họa. Trên một volume PostgreSQL trống, thực hiện bước nạp trước khi khởi động API:

```powershell
docker compose -f app/compose.yaml up -d --wait postgres redis
docker compose -f app/compose.yaml cp app/demo/postgres.backup postgres:/tmp/vnn-demo.backup
docker compose -f app/compose.yaml exec -T postgres pg_restore -U vnn -d vnn_ml --no-owner --no-privileges --exit-on-error /tmp/vnn-demo.backup
docker compose -f app/compose.yaml up --build -d --wait
docker compose -f app/compose.yaml exec -T postgres rm /tmp/vnn-demo.backup
```

Xem lỗi nạp trọng số bằng `docker compose -f app/compose.yaml logs --tail 100 model-service api-service worker-service`. Dừng ứng dụng bằng `docker compose -f app/compose.yaml down`. Các volume dữ liệu được giữ để dùng lại.

## Biên dịch báo cáo

Cài XeLaTeX, BibTeX, Times New Roman và Cambria Math. Từ thư mục gốc, chạy trên PowerShell:

```powershell
Set-Location report/source_latex
xelatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
xelatex -interaction=nonstopmode -halt-on-error main.tex
xelatex -interaction=nonstopmode -halt-on-error main.tex
Copy-Item main.pdf ../DangNguyenTanTai_2570357_CO5087.pdf -Force
```

Nội dung bài báo thuộc [VietNamNet](https://vietnamnet.vn/). Dự án liên kết URL và chuyên mục để truy vết nguồn. Tham khảo [PhoBERT của VinAI](https://github.com/VinAIResearch/PhoBERT), [model card PhoBERT-base-v2](https://huggingface.co/vinai/phobert-base-v2) và [PyVi](https://github.com/trungtv/pyvi) để xem điều khoản của từng thành phần.
