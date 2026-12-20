# blockfdr-lab — Kiểm soát FDR tại biên trực tuyến (BLOCK)

Mô phỏng chính xác bài báo **Yifan Zhang, Wentao Zhang, Changliang Zou,
Haojie Ren, "Online generalized boundary false discovery rate control
under arbitrary dependence"** (arXiv:2612.28908, nộp 17/12/2026; đã đọc
abstract + toàn văn HTML Mục 1–6 và Phụ lục C.3/D).

Bài toán: kiểm định trực tuyến từng giả thuyết khi nó đến, không được
sửa quyết định cũ. Tiêu chí **online k-boundary FDR** là xác suất cả
`k` phát hiện kém ý nghĩa nhất (p-value lớn nhất trong tập bác bỏ)
đều là giả. **BLOCK** giữ một *chứng chỉ closed-testing* cho biên hiện
tại: phát hiện mới nằm dưới sàn biên `B` được nhận miễn phí, phát
hiện làm thay đổi biên phải qua mức nhận biên `β_t` sao cho mọi giả
thuyết giao chứa biên ứng viên đều bị bác bỏ bởi kiểm định cục bộ
`k`-local. Định lý 1: xác suất biên hoàn toàn giả xuất hiện *bất kỳ
lúc nào* trên dòng ≤ `α`, dưới phụ thuộc tùy ý, kể cả dừng phụ thuộc
dữ liệu.

Repo này cài đặt và kiểm chứng bằng số hữu tỉ chính xác (`Fraction`)
những phần kiểm chứng được:

- **Kiểm định cục bộ + chứng chỉ**: `φ_J^k` (pt. 4) với phân bổ chi
  tiêu chung `c_m = kα γ_m` (pt. 19), chứng chỉ `C_t(M)` (pt. 6)
  liệt kê toàn bộ `2^{t-k}` giả thuyết giao.
- **BLOCK exact** (pt. 8): `β_t` tính hai cách độc lập — liệt kê giao
  lịch sử (Lemma 3) và DP hạng `O(k2^k)` của Theorem 2/Algorithm 1
  (pt. 21–22, 34–35) — khớp nhau trên mọi lịch sử kiểm tra.
- **Bản sufficient** tập được bảo vệ (pt. 14–15, 18, 20), **memory
  decay** (pt. 27–30) và **feedback** exact (pt. 31–32, liệt kê).
- **Xác suất chính xác** trên lưới p-value rời rạc bằng gộp trạng thái
  (trọng số nguyên, chia mẫu chung ở cuối; gộp outcome `p` vượt ngưỡng
  hiện tại — đã kiểm chứng bằng liệt kê toàn bộ đường đi), gồm các
  coupling phụ thuộc của p-value null: comonotonic, antithetic, sao
  chép khối, dịch vòng (cyclic shift) — mọi biên đều đúng uniform.
- **Baseline**: OCP-style (closure không có nhánh biên), alpha-spending
  thuần, mức hằng `α`, và quy tắc thưởng alpha cách điệu (level tăng
  theo số bác bỏ cũ — *không phải* LORD++, chỉ là cơ chế tối thiểu mà
  tiêu chí biên sinh ra để kiểm soát).
- **Giải tích**: cận power Proposition 3, luật `B_∞` chính xác
  Proposition 4, ví dụ sắc của bất đẳng thức Markov sau pt. (4).

Ranh giới ghi rõ: `poly2[200]` là `γ_m ∝ 1/m²` cắt cụt tại 200 rồi
chuẩn hoá hữu tỉ (bài báo dùng `1/ζ(2)`); bảng feedback và dài hạn là
Monte Carlo có seed (mô hình Gaussian Mục 4 của bài: `α=0,1`,
`π₁=0,3`, `μ_c=3`, `T=1000`); lưới rời rạc `G=20` làm sàn biên `B`
thường chạm giá trị lưới nhỏ nhất `0,05`.

Thư viện chuẩn thuần, 29 test (~4 giây), benchmark 15 bảng (~163 giây).

## Phát hiện chính (benchmark 15 bảng)

- **Ví dụ Phụ lục C.3 tái lập nguyên văn**: `k=2`, `α=0,05`,
  `c=(0,04;0,03;0,02;0,01)`, `p=(0,005;0,035;0,018)` — cả hai bản bác
  bỏ `{1,3}`; tại `t=4` mức sufficient `0,02` < `β` exact `0,03` nên
  `p₄=0,025` tách hai bản. Nhưng ngoài ví dụ chế tạo này, khe hở gần
  như không xuất hiện: 2000 dòng liên tục `T=15`, `α=2/5` telescoping,
  mức exact cao hơn sufficient ở 27/30000 bước (`k=2`, khe hở tối đa
  `0,0667`) và 0/30000 (`k=3`), **0 dòng nào khác quyết định**. Xác
  suất chính xác của hai bản trùng nhau tới 4 chữ số ở `k=1,2,3`.
  Chứng chỉ biên không hỏng lần nào (0/189 + 0/101 kiểm tra liệt kê).
- **Nhánh biên là toàn bộ power, không tốn lỗi biên.** Chính xác
  (`α=1/5`, lưới 20, `π₁=3/10`, `T=8`, uniform[3], `k=1`): BLOCK và
  OCP-style cùng ever-error `0,0971`, nhưng power `0,0652` so `0,0529`
  và `E[R]` `0,312` so `0,250`; alpha-spending thuần power `0,0493`.
  Dài hạn MC: BLOCK power `0,474` so OCP `0,029` (poly2) và `0,436` so
  `0,055` (uniform[100]), cùng bFDR từng cặp — đúng cơ chế Hình 4 của
  bài báo, biên độ còn lớn hơn vì tín hiệu Gaussian `μ=3` mạnh.
- **Mức hằng và thưởng alpha phá vỡ biên.** Chính xác `k=1`: mức hằng
  ever-error `0,559` (gấp 2,8 lần `α=0,2`), thưởng alpha `0,106` với
  FDP `0,0975` trông "đẹp" nhưng lỗi biên đã vượt BLOCK. Dài hạn MC:
  thưởng alpha (trần `0,1`) ever bFDR `1,000`, final `0,787`, FDP
  `0,195` — tỉ lệ giả trung bình che giấu biên gần như chắc chắn giả,
  đúng cảnh báo về LORD++ của bài (bFDR `~0,8` tại `T=1000`).
- **Phụ thuộc tùy ý: cận `α` giữ nguyên, coupling xấu nhất vẫn dưới
  `α`.** Global null chính xác: BLOCK `k=1` ever-error độc lập
  `0,143`, comonotonic `0,050`, antithetic `0,100`, block2 `0,098`;
  `k=2` tối đa `0,100` ở mọi coupling. Tìm kiếm tham lam coupling dịch
  vòng xấu nhất: BLOCK `0,150` (`k=1`) so mức hằng `1,000`; `k=2`:
  `0,100` so `0,700`. Có tín hiệu thay thế, phụ thuộc *giảm* lỗi biên
  (comonotonic `0,046` < độc lập `0,097`) vì null nhỏ đi theo cụm.
- **Dừng đối kháng không phá được BLOCK.** Ever-error = final-error
  `0,0971` tại mọi `T=4,6,8` trong mô hình lưới (biên đóng băng sau
  khi chi tiêu cạn), trong khi mức hằng ever tăng `0,400 → 0,559` và
  thưởng alpha `0,102 → 0,106` — phần tăng là đúng khoảng trống mà
  dừng phụ thuộc dữ liệu khai thác.
- **Tác dụng của `k` đảo chiều theo lịch chi tiêu** (đúng Mục 4.1):
  MC dài hạn poly2 power giảm `0,474 → 0,325 → 0,208` khi
  `k=1,2,5`; uniform[100] power tăng `0,436 → 0,502 → 0,548`. Ở quy
  mô chính xác nhỏ, `k` lớn luôn giảm lỗi biên mạnh (`0,097 → 0,014 →
  0,003`) nhưng biên khó hình thành hơn (formed `0,213 → 0,060 →
  0,023`) và FDP tăng (`0,097 → 0,180 → 0,312`) vì warm-up được chi
  tiêu `kα`.
- **Feedback là đòn bẩy power lớn nhất trong các mở rộng.** MC rời rạc
  `k=2`: không feedback power `0,088`, formed `0,075`; delay 3 power
  `0,157`; delay 0 power `0,208`, formed `0,368` — gần gấp ba tỉ lệ
  hình thành biên, ever-error vẫn `≤0,013 << α`. Memory decay ngược
  lại: `η=1/2` làm ever-error (theo tiêu chí biên decay) tăng nhẹ
  `0,097 → 0,106` và power giảm `0,065 → 0,053` ở quy mô nhỏ — decay
  đổi *định nghĩa* biên chứ không mua power.
- **Proposition 4 khớp MC tới sai số lấy mẫu**: CDF `B_∞` tại
  `x=c/4,c/2,3c/4` lệch tối đa `0,006` (20000 reps, `m₀=10,50,100`);
  `E[F(B_∞)]` MC `0,509/0,493/0,436` so tích phân (26)
  `0,507/0,493/0,436`. **Proposition 3** cận dưới power uniform[100]
  `0,351–0,371` khá sát power MC `0,436–0,548`, nhưng với poly2 cận
  sụp xuống `0,025/0,014/0,0001` — sàn `h_m=c_m` suy giảm quá nhanh
  nên cận gần như vô dụng dù power thật cao nhất ở `k=1`.
- **Bất đẳng thức Markov sau pt. (4) là sắc**: cấu trúc chọn tập hit
  `k` phần tử đều với xác suất `α` đạt `P(φ_J=1)=α` nguyên văn với
  biên hit đúng `c=kα/|J|` — không cải thiện được kiểm định cục bộ
  nếu chỉ biết biên.

## Chạy

```bash
python3 -m unittest discover -s tests
python3 -u benchmarks/bench_blockfdr.py
```

## English summary

Exact rational simulation of BLOCK (online k-boundary FDR control
under arbitrary dependence, arXiv:2612.28908): closed-testing boundary
certificates by brute force, exact admission levels via both
intersection enumeration and the O(k2^k) rank DP of Theorem 2, the
protected-set sufficient implementation, memory-decay and feedback
variants, and exact state-merged probabilities on discrete p-value
grids under independent and coupled (comonotonic/antithetic/block/
cyclic-shift) null dependence. The Appendix C.3 example is reproduced
exactly, yet the exact-vs-sufficient gap almost never changes a
decision (0/2000 continuous streams); the boundary branch supplies
essentially all of BLOCK's power over OCP at identical boundary error;
constant and alpha-reward rules inflate boundary error far beyond
alpha while FDP stays deceptively small; worst cyclic couplings keep
BLOCK below alpha where the constant rule hits 1.0; feedback nearly
triples boundary formation, memory decay does not buy power;
Proposition 4's limiting-boundary law matches Monte Carlo, while
Proposition 3's power bound is informative for uniform spending and
nearly vacuous for polynomial spending. Standard library only,
29 tests, 15-table benchmark.
