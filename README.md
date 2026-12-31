# prism-lab

Kiểm chứng số học (census) các con số trong abstract của PRISM — khôi phục
độ chính xác cho DINOv3 lượng tử hóa INT4 bằng cách khôi phục chọn lọc một
phần trọng số lên độ chính xác cao hơn.

**Nguồn:** arXiv:2612.45643, Ren, Chu, Li, Kurapati, nộp 28/12/2026.
Chỉ đọc abstract chính thức trên arXiv; không chạy mô hình gốc. Mọi phép
tính dùng `Fraction` chính xác, thư viện chuẩn thuần.

## Abstract nói gì

- Lượng tử hóa INT4 đối xứng theo kênh trên ViT-B/16 và ConvNeXt-B làm giảm
  accuracy ImageNet trong mô phỏng; so sánh các metric chọn lọc cộng baseline
  ngẫu nhiên ở 5 mức hạt: trọng số, kênh, attention-head, block, layer.
- Gradient weighting thu hồi **88,0–90,6%** khoảng FP32–INT4 ở ngân sách
  **5% theo trọng số** trên ImageNet-1k.
- ImageNet-100: hiệu chuẩn vùng salient cải thiện *một số* kết quả kênh ngân
  sách thấp của ViT so với activation weighting, nhưng không nhất quán so
  với vùng ngẫu nhiên (0 con số).
- NVFP4 gốc trên RTX 5080 Laptop: khôi phục kênh 5% (ViT) / 2% (ConvNeXt)
  đưa cả hai về trong **0,14 điểm phần trăm** so với BF16 đặc; cấu hình ViT
  dùng ít hơn **68%** bộ nhớ GPU thường trú, throughput batch-32 cao hơn
  **32%** dưới CUDA graphs, latency batch-1 cao hơn (không số).
- RTX 3080: W8A8 đầy đủ accuracy cao hơn và tốn ít lưu trữ thường trú hơn
  các cấu hình khôi phục kênh W4A8 đã thử.
- Abstract không in bất kỳ accuracy tuyệt đối nào (FP32/INT4/BF16/NVFP4),
  không CI/seed, không kích thước tập hiệu chuẩn, không giá trị tuyệt đối
  của bộ nhớ/throughput/latency, không nói tập dữ liệu của benchmark NVFP4,
  và không nói đầu nào của khoảng 88,0–90,6% thuộc mô hình nào.

## Phát hiện

1. **Phần khoảng còn hở là 9,4–12,0% của khoảng gốc** — nhưng khoảng gốc
   không in nên điểm tuyệt đối còn thiếu không biết: khoảng gốc 2 điểm →
   còn thiếu 0,188–0,240 điểm; khoảng gốc 10 điểm → 0,940–1,200 điểm.
   "Thu hồi ~90%" tương thích cả hai.
2. **Hiệu suất giảm dần rất dốc:** 5% ngân sách đầu thu 17,60–18,12% khoảng
   cho mỗi điểm ngân sách; 95% còn lại trung bình chỉ 0,099–0,126% cho mỗi
   điểm — tỉ lệ 139–183 lần. Đây là hệ quả số học của chính con số 88–90,6%
   ở 5%, và cũng là lý do baseline ngẫu nhiên (kỳ vọng tuyến tính ~5% khoảng
   nếu mọi trọng số như nhau) không được in số để so.
3. **Bộ nhớ: số đo cao hơn số học bit thuần.** Khôi phục 5% trọng số lên
   BF16 trong nền 4-bit cho trung bình 4,60 bit = 28,75% kích thước BF16
   (tiết kiệm 71,25%); báo cáo tiết kiệm 68% (còn 32%). Chênh 3,25 điểm của
   kích thước BF16 là overhead (scale/metadata/đệm) hoặc ngân sách 5% *kênh*
   chứa hơn 5% *trọng số* — abstract không tách hai khả năng. ConvNeXt 2%
   theo bit thuần là 4,24 bit = 26,50%, nhưng bộ nhớ ConvNeXt không báo.
4. **Nghịch lý lưu trữ RTX 3080 cần giải thích ngoài bit:** hỗn hợp 4/16-bit
   chỉ bằng W8 thuần khi phần khôi phục đạt 1/3 trọng số; ở 5% là 4,60 bit
   so với 8. W8A8 "ít lưu trữ hơn" W4A8 khôi phục kênh do đó phải đến từ
   metadata/chỉ số/đóng gói không hiệu quả hoặc phần khôi phục theo trọng
   số lớn hơn nhiều so với % kênh — abstract không in thành phần lưu trữ.
5. **0,14 điểm là biên rất mỏng so với nhiễu mẫu:** trên 50.000 ảnh, 0,14
   điểm = 70 ảnh, trong khi SE không ghép cặp của một accuracy quanh 85%
   là ~0,160 điểm; trên 5.000 ảnh chỉ là 7 ảnh (SE ~0,505 điểm). Abstract
   không nêu tập/mẫu số của benchmark NVFP4, không CI ghép cặp, và "trong
   vòng 0,14 điểm" không nói phía dưới hay trên BF16. Ngân sách hai mô hình
   cũng khác nhau 2,5 lần (5% vs 2%) nên hai biên 0,14 không cùng điều kiện.
6. **Đa so sánh không hạch toán:** 5 mức hạt × nhiều metric chọn lọc (số
   lượng không in) × 2 mô hình × ít nhất 2 tập dữ liệu, nhưng chỉ khoảng tốt
   nhất được in số; kết quả ImageNet-100 chỉ nói "một số" cải thiện, không
   mẫu số. Throughput +32% ở batch-32 (= −24,24% thời gian) đi kèm latency
   batch-1 cao hơn không số, nên điểm giao nhau theo batch không xác định.

## Chạy

```bash
python3 -m unittest -v   # 16 test
python3 benchmark.py     # 6 bảng census
```

## English summary

Exact-arithmetic census of the PRISM abstract (arXiv:2612.45643): gradient
weighting recovers 88.0–90.6% of the FP32–INT4 gap at a 5% per-weight
budget, leaving 9.4–12.0% of an unreported gap; the first budget points are
139–183× as effective per point as the rest on average. Pure bit arithmetic
predicts 28.75% of BF16 size at 5% BF16 restoration versus 32% reported,
and mixed 4/16-bit storage only matches plain W8 at a 1/3 restored
fraction, so the RTX 3080 storage result must come from overhead the
abstract does not itemize. The 0.14 pp NVFP4 margin is 70 images on 50k,
below the ~0.160 pp unpaired SE at 85% accuracy, with no dataset, CI, or
absolute accuracy printed.
