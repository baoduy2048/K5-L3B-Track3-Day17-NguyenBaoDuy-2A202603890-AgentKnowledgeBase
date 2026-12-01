# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Bảo Duy · **MSSV:** 2A202603890 · **Provider / model:** `LLM_PROVIDER=claude-cli`, `MODEL_STRONG=claude-sonnet-5-5`, `MODEL_FAST=claude-haiku-5-5`

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** mọi hệ thống trả lời cùng 25 câu, cùng generator `MODEL_STRONG` (`flat_rag.generate`), cùng judge; chi phí judge bị loại (`reset_usage()` trước và sau khi chấm). Token được đếm trong `threading.local()` của `kb/llm.py`: mỗi câu chạy trên một thread (`llm.imap`), nên token của thread nào cộng vào `Usage` của thread đó, không lẫn giữa các câu.
2. **Metadata** (front-matter): `url`, `title`, `section`, `prev`, `next`, `links`, `symbols`. `prev/next` → cạnh `NEXT` (Part 5) và trang kế trong `follow_links` (Part 3); `links` → `follow_links` và cạnh `LINKS_TO`; `symbols` → node `sym:` và cạnh `MENTIONS`/`MEMBER_OF` (Part 5), làm seed cho GraphRAG (Part 6).
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán: flat RAG thua ở **conflict**, **aggregation** và **multi_hop**, vì top-k chunk khó gom đủ nhiều trang hoặc thấy được hai trang mâu thuẫn nhau.

## 1. Khám phá corpus

| Section | Số trang |
|---|---|
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |
| **Tổng** | **110** |

Trang dài nhất / ngắn nhất: `graph-nexus-timeline-js-api` (41.246 ký tự) / `examples-teammessages` (105 ký tự); trung vị 2.836, trung bình 4.033 ký tự · Số cặp gần trùng (Jaccard tập từ ≥ 0,5): 24 cặp, trong đó 19 cặp `timeline-js-X` ↔ `timeline-react-X` (≥ 0,9: 7 cặp, đều js↔react) · Top symbol (số trang): `Chart.load` 12, `Chart.layout` 10, `Chart.foreground` 8, `Chart.merge` / `Chart.options` / `Chart.setProperties` / `Chart.expand` / `Graph.neighbours` 6; 266 symbol khác nhau, 185 symbol chỉ xuất hiện ở 1 trang, 76/110 trang không khai báo symbol

**Nhận xét:** Corpus bị lệch: vài trang API rất dài (41 nghìn ký tự) cạnh các trang ví dụ chỉ vài trăm ký tự, nên một trang dài có nhiều chunk khớp và chiếm hết top-k. 19 cặp `timeline-js` ↔ `timeline-react` gần như trùng nhau, nên top-k dễ bị lặp nội dung và khó biết chunk thuộc nền tảng nào. Symbol rất thưa (185/266 chỉ xuất hiện ở 1 trang, 76 trang không có symbol), nên tra cứu theo tên API chỉ hiệu quả với một phần nhỏ corpus.

## 2. Chunking, BM25, flat RAG

`fixed` 499 chunk (1.200 ký tự, overlap 200) · `heading` 808 chunk (trung vị 386 ký tự). BM25 top-6, recall tính ở mức trang:

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 (WebGL support) | `integrations-webgl` | hạng 1 (chunk mở đầu trang) | hạng 1 (`WebGL > How to check if your environment supports WebGL`) |
| q08 (map mode) | `basics-map-mode` | 6/6 chunk cùng trang | 5/6 chunk, thêm `api#16` |
| q11 (PDF, conflict) | `about-security`, `features-pdf-export`, `integrations-third-party-libraries` | 2/3, **thiếu `features-pdf-export`** | 3/3 |
| q16 (aggregate links) | `features-aggregate-links` | hạng 1 | hạng 1 |
| q18 (deprecation + upgrading) | `about-deprecation-process`, `installing-upgrading` | 1/2 | 1/2 (cả hai bị `timeline-js-alpha-beta-features` chiếm chỗ) |
| q09 (combos + map mode) | `basics-combos`, `basics-map-mode` | 1/2 | 1/2 |
| q23 (performance, combos, layout) | 3 trang | 3/3 | 3/3 |

Trên 23 câu có gold:

| Chiến lược | Recall@6 | Recall@3 | MRR trang gold đầu tiên | Số trang khác nhau trong top-6 | Context ≈ token/câu |
|---|---|---|---|---|---|
| `fixed` | 0,920 | 0,884 | 0,862 | 3,74 | ~1.660 |
| `heading` | **0,935** | **0,899** | **0,946** | 3,39 | **~920** |
| `heading` bỏ breadcrumb (ablation) | 0,935 | 0,899 | 0,886 | 3,78 | ~910 |

Recall@6 gần trần ở cả hai cách vì câu hỏi nêu đúng tên API. `heading` thắng ở **MRR** (0,946 so với 0,862) và **context ngắn hơn ~45%**. Câu nhiều trang (q09, q18) vẫn thiếu một trang gold vì một trang nhiều section khớp chiếm hết top-6. **Breadcrumb** thêm từ khoá chủ đề cho section thân ngắn (`PDF Export > Dependencies` chỉ có "None. The PDF writer is built into Nexus…"); bỏ breadcrumb thì MRR giảm còn 0,886. **Tokenizer** tách `GraphNexus.webGLSupport()` thành cả token nguyên lẫn `web`, `gl`, `support`, nên câu hỏi diễn đạt bằng lời vẫn khớp tên API. Chưa bật embedding.

## 3. Agentic loop

`max_steps=4`, search ban đầu k=4, chạy 12 câu (q01, q06, q09, q10, q11, q14, q17, q18, q21, q23, q24, q25).

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (WebGL support) | 1 | `answer` | judge thấy đủ ngay sau search ban đầu (`webGLSupport()` có trong chunk hạng 1) |
| q25 (Svelte, có `follow_links`) | 4 | `search(Graph Nexus Svelte installation)` → `search(… Svelte integration install)` → `follow_links(graph-nexus)` → `open_page(…installing-installing-graph-nexus)` | hết `max_steps`, `sufficient=False` → trả lời *"The documentation does not cover this."* |
| q24 (giá license) | 4 | `search` → `search` → `follow_links(…and-typescript)` → `search` | hết `max_steps`, `sufficient=False` → từ chối đúng |
| q17 (beta → production, kẹt) | 4 | `search` → `open_page(features-aggregate-links)` → `search` → `search` (không thêm gì) | **kẹt**: hành động cuối không thêm bằng chứng mới |
| q09 (combos + map mode) | 3 | `open_page(basics-map-mode)` → `search(open combos map mode …)` → `answer` | đủ |

`follow_links` chỉ xuất hiện ở hai câu unanswerable (q24, q25); câu có đáp án thì judge chọn `open_page` hoặc `search` mới. 4/12 câu đủ ngay bước 1, nhưng **q11 là rủi ro**: k=4 thiếu `features-pdf-export` mà judge vẫn cho là "đủ", nên bỏ lỡ một phía của mâu thuẫn. Câu unanswerable chạy hết 4 bước, trong khi flat từ chối đúng với 1 lời gọi.

**Chi phí so với flat** (trung bình 12 câu; token ước lượng ≈ ký tự/4):

| | Lời gọi LLM/câu | Token input/câu | Latency/câu |
|---|---|---|---|
| `flat` | 1 (strong) | ~1.080 | ~5,2 s |
| `agentic` | 3,3 (1 strong + 2,3 fast) | ~5.150 (**≈ 4,8×**) | ~17,3 s (**≈ 3,3×**) |

Câu đủ ngay chỉ thêm 1 lời gọi fast; câu kẹt như q17 tốn ≈ 10× flat. Câu trả lời của agentic và flat gần như trùng nhau vì recall của flat đã cao, nên tăng `k` có thể rẻ hơn thêm vòng lặp.

## 4. Compiled wiki

110 trang → 22 trang chủ đề; 16 trang `timeline-react-*` gộp vào bản `timeline-js-*` (riêng `migration` giữ lại nên q14 vẫn đúng). `_lint.md` có **46 dòng `CONFLICT:`** (thêm 6 dòng bộ lọc bắt nhầm chữ "conflict"). Kiểm tra trên trang gốc:

| Dòng `CONFLICT:` (wiki `export` / …) | Kiểm tra trang gốc | Kết luận |
|---|---|---|
| "The PDF writer is built in, and PDF export needs no extra dependency, import or script tag [graph-nexus-features-pdf-export] vs PDF export uses PDFKit and can also use SVG-to-PDFKit [graph-nexus-integrations-third-party-libraries]" | `features-pdf-export`: *"None. The PDF writer is built into Nexus…"*; `third-party-libraries` dòng 25: *"PDF export uses PDFKit and can also use SVG-to-PDFKit."*; `about-security` dòng 27: *"Using PDF chart export requires importing PDFKit…"* | Mâu thuẫn thật (đây là mâu thuẫn được cài sẵn cho q11) |
| `timeline-migration`: "`showEventFolds` remains `false` by default… vs event folds are shown by default [graph-nexus-timeline-js-events]" | `timeline-js-events` dòng 121: *"Event folds are shown by default"*; `timeline-js-migration` dòng 70: bảng `showEventFolds | false | false` | Thật |
| `layouts`: "Lens is described as the default layout… inside open combos [layout-basics] vs lens is the default only for circular combos, and grid… for rectangular ones [basics-combos]" | `layout-basics` dòng 73: *"Lens is the default layout for arranging items inside open combos."* | Thật (một trang nói chung chung hơn trang kia; liên quan q04) |
| `dependencies-security`: "Deployment requires a file at least 20% larger… [best-practices-obfuscation-requirements] vs no bundle-size padding… is required [timeline-js-obfuscation-requirements]" | dòng 31 *"at least 20% larger"* vs *"ships readable ES-module source and does not require obfuscation, bundle-size padding…"* | Thật |
| `map-mode`: "Leaflet ships inside the package… [site] vs map mode requires importing Leaflet as a third-party plugin [about-security]" | `site` dòng 94: *"Map mode uses Leaflet, which ships inside the package"* | Thật |
| `rendering-performance`: "default rendering mode is `'auto'` [about-performance] vs the default is WebGL [basics-architecture]" | `architecture`: *"WebGL (default)"*; `performance`: *"default 'auto' mode"* | Có thể hoà giải được (auto có thể chọn WebGL); model cũng tự ghi chú như vậy |
| `frameworks`: "React, Vue and Angular quick starts require a current Node.js LTS… vs Rollup and webpack… require the latest Node.js" | Các hướng dẫn khác nhau cho các setup khác nhau | Dương tính giả (model tự thừa nhận "These guides cover different setups") |

Wiki **bắt được mâu thuẫn PDF** (q11) mà flat/agentic bỏ lỡ; `--ask` nêu đủ hai phía. Nhưng độ chính xác thấp: nhiều dòng chỉ là khác setup/component, và mâu thuẫn PDF lặp 8 lần. **Chi phí index:** 132 lời gọi (110 fast + 22 strong), 222.989 / 83.845 token, **≈ 0,69 USD** (ước lượng).

## 5. Knowledge graph

**939 node / 3.606 cạnh** (bản `--no-llm`: 398 / 1.398). Chi phí index: 110 lời gọi strong, 121.682 / 41.046 token, **≈ 0,65 USD**.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node `Symbol` / `Page` / `Section` / `Object` | 266 / 110 / 11 / 11 (= 398) | deterministic |
| Node thực thể LLM: `Feature` 147, `Option` 123, `Value` 91, `Component` 62, `Method` 55, `Library` 36, `Mode` 16, `Event` 11 | 541 | llm |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 (= 1.242) | deterministic |
| `CONFIGURED_BY` / `REQUIRES` / `PART_OF` / `DEFAULT_IS` / `ALTERNATIVE_TO` / `IGNORES` / `INCOMPATIBLE_WITH` / `REPLACED_BY` | 207 / 171 / 171 / 92 / 46 / 40 / 28 / 8 (= 763) | llm |
| `MENTIONED_IN` / `RELATED` | 1.001 / 600 (= 1.601) | derived |

Lớp LLM tăng `RELATED` từ 156 lên 600. **Bị loại:** ontology 0% (0/764), evidence 0,13% (1/764, evidence rỗng); lỗi còn lại nằm ở nghĩa.

**Triple hữu ích:** `3D view -[INCOMPATIBLE_WITH]-> map mode` (trả lời thẳng q10) · `PDF export -[REQUIRES]-> PDFKit` (gom nguồn q11) · `graph.pageRank / graph.degrees -[IGNORES]-> Self Links` (nối hai trang của q06). **Triple sai lọt qua:** `chart.load -[INCOMPATIBLE_WITH]-> map mode`; evidence nói `load()` *thoát* map mode. Nó lọt vì `evidence_ok` chỉ kiểm tra câu trích có trong trang, không kiểm tra nghĩa. Chuẩn hoá tên còn yếu: `Leaflet` / `leaflet.js` vẫn là hai node.

## 6. GraphRAG

`hops=2`, `HUB_DEGREE=40`, `MAX_FACTS=40`, `MAX_PAGES=6`. **q11:** seed `pdf export`, `nexus` + 3 trang BM25; subgraph 169 node / 382 cạnh, context có **3/3 trang gold** (chung 5/6 trang với flat). Dù vậy graph và hybrid vẫn trả lời một phía ("requires PDFKit"), vì ontology không có quan hệ phủ định và đoạn văn gắn cho `features-pdf-export` là *Introduction*, không phải *Dependencies*. **Bỏ hub cut-off:**

| Câu | Có cut-off (node / cạnh / trang chạm tới) | Không cut-off | Context / câu trả lời |
|---|---|---|---|
| q11 | 169 / 382 / 41 | 341 / 929 / 95 | giống hệt (2.378 token), câu trả lời giống hệt |
| q10 | 257 / 646 / 87 | 553 / 1.501 / 96 | giống hệt; cả hai trả lời đúng *"map mode is always 2D: `view3d` is ignored"* |
| q06 | 229 / 572 / 66 | 407 / 1.199 / 104 | giống hệt; cả hai trả lời đúng (PageRank và degrees bỏ qua self links) |

Không có cut-off, BFS đi xuyên hub như `api-signatures` (bậc 201) và chạm 86–95% số trang, nhưng context không đổi vì chỉ giữ 40 fact điểm cao nhất. Cut-off giữ subgraph có ý nghĩa chứ không tăng độ chính xác. Đã sửa lỗi thứ tự seed phụ thuộc hash của `set` khiến context đổi giữa các lần chạy.

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 10% | 0% | 5.55 | 1.0 | 47 / 232 | 0.0024 | 0 |
| flat | 94% | 93% | 4.79 | 1.0 | 1117 / 118 | 0.0034 | 0 |
| agentic | **96%** | 92% | 12.34 | 2.7 | 3453 / 231 | 0.0039 | 0 |
| wiki | 82% | 93% | 4.45 | 1.0 | 1944 / 129 | 0.0052 | 0 |
| graph | 76% | 81% | 4.40 | 1.0 | 2692 / 100 | 0.0064 | 0 |
| hybrid | 86% | **98%** | 4.25 | 1.0 | 2865 / 108 | 0.0068 | 0 |

Chi phí index một lần: wiki 0,69 USD, graph 0,65 USD. Accuracy theo loại (%): single_hop (13) flat = agentic 100, graph 85, hybrid 88, wiki 77 · multi_hop (4) agentic 100, flat/wiki/hybrid 88, graph 50 · cross_component (3) flat = agentic 100 · aggregation (2) và conflict (1) **wiki 100** · unanswerable (2) tất cả 100.

1. **Thắng theo loại:** flat/agentic thắng single_hop và cross_component vì câu hỏi gọi đúng tên API. Agentic thắng multi_hop (q18: `open_page(about-deprecation-process)`, 1 so với 0,5 của flat). Wiki thắng conflict (q11, nhờ dòng `CONFLICT:`) và aggregation (q07, chỉ wiki liệt kê đủ betweenness, PageRank, eigencentrality). Graph kém ở multi_hop: q14, q17, q19 trả lời "does not cover", q18 bỏ sót quy tắc 6 tháng; hybrid cứu được q14, q17, q19. So với dự đoán ở mục 0: flat thua đúng ở conflict và aggregation, nhưng multi_hop vẫn đạt 88%.
2. **Recall chỉ giải thích một phần:** hybrid recall 98% nhưng accuracy 86%; wiki và flat cùng recall 93% nhưng 82% so với 94%. q11 đủ 3/3 trang gold vẫn 0,5; q02 với wiki được 0 dù fact có trong wiki, vì chunk *How to* chứa nó không lọt top-6. Đúng trang ≠ đúng đoạn ≠ đúng fact.
3. **Hoà vốn** = chi phí index ÷ (USD/câu của flat − USD/câu của wiki/graph). Wiki (0,0052) và graph (0,0064) đắt hơn flat (0,0034) mỗi câu vì context dài hơn, nên **không bao giờ hoà vốn**; chỉ đáng tiền nhờ chất lượng ở conflict/aggregation.
4. **Kiểm tra tay 5 câu: đồng ý với judge 4/5.**

| Câu · hệ thống | Judge | Tôi chấm | Ghi chú |
|---|---|---|---|
| q11 · flat | 0,5 | 0,5 | trả lời "cần PDFKit", không nêu mâu thuẫn, đúng quy tắc "chọn một phía = 0,5" |
| q07 · flat | 0,5 | 0,5 | thiếu betweenness (dòng 36 của trang centrality ghi `directed:true`) |
| q14 · graph | 0 | 0 | từ chối trong khi tài liệu có câu trả lời |
| q02 · wiki | 0 | 0 | không có `GraphNexus.mode('canvas')`, không có "trước khi tạo chart" |
| q19 · closed_book | 0,5 | **0** | đoán chung chung, tự thừa nhận "none confirmed for this SDK"; một gợi ý (wildcard import) trùng đáp án do may mắn. Judge cho 0,5 là dễ dãi |

   Judge và generator cùng là Sonnet 5.5, nên có thể thiên vị văn phong của chính mình và câu dài (Panickssery et al. 2024; Zheng et al. 2023), như ở q19. Nên dùng judge khác họ model.
5. **Ý nghĩa thống kê** (bootstrap 1000 lần trên 25 câu, seed 0, CI 95% của hiệu accuracy):

| So sánh | Hiệu | CI 95% | Kết luận |
|---|---|---|---|
| flat − closed_book | +84 pt | [+72, +94] | có ý nghĩa |
| agentic − flat | +2 pt | [0, +6] | **chứa 0**, chưa đủ bằng chứng agentic hơn flat |
| wiki − flat | −12 pt | [−24, 0] | chứa 0 (sát biên) |
| graph − flat | −18 pt | [−32, −6] | có ý nghĩa: graph kém flat |
| hybrid − flat | −8 pt | [−16, −2] | có ý nghĩa: hybrid kém flat |
| hybrid − graph | +10 pt | [−4, +26] | chứa 0 |
| agentic − hybrid | +10 pt | [+2, +20] | có ý nghĩa |

   Với 25 câu, CI rộng ±10–15 điểm; chênh dưới ~10 điểm chưa kết luận được, và ưu thế conflict của wiki chỉ dựa trên 1 câu.

**Giới hạn:** 25 câu, chạy 1 lần nên không đo được phương sai; judge cùng model với generator; `claude-cli` không trả token thật (ước lượng ký tự/4), giá lấy từ `.env`; latency có cộng thời gian khởi động CLI; tham số để mặc định.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (BM25 + heading chunk) làm mặc định, nâng lên agentic cho câu nhiều phần, và chạy wiki compile như một công cụ kiểm tra tài liệu chứ không phải hệ thống hỏi–đáp**, vì trên bộ tài liệu này flat đã đạt 94% với chi phí và độ trễ thấp nhất."*

Agentic chỉ hơn flat 2 điểm (chưa có ý nghĩa) nhưng chậm ~2,6 lần, nên chỉ bật cho câu multi-hop. Graph và hybrid kém flat có ý nghĩa thống kê và không hoà vốn chi phí index. Wiki có giá trị nhất ở việc phát hiện mâu thuẫn (q11), nên chạy định kỳ để báo người viết sửa tài liệu gốc. Kết luận cần kiểm lại với bộ câu hỏi lớn hơn và judge khác họ model.
