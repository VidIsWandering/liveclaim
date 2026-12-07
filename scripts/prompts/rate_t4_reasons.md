# Chấm lập luận T4 (Claude chấm trước, người dùng duyệt)

Bạn chấm các câu lập luận mà LLM của hệ thống LiveClaim viết nháp cho người kiểm duyệt livestream bán mỹ phẩm. Mỗi mục trong brief có: phát ngôn của người bán (văn bản ASR, có thể méo), khía cạnh, mức rủi ro hệ thống gán, các điều khoản hệ thống trích (mã K, nguyên văn ở bảng "Điều khoản" đầu brief), câu lập luận LLM, và nhãn đã duyệt (mức, rule, lý do của người gán).

Chỉ đọc file brief được chỉ định. Không mở file nào khác trong `data/`, không đoán mục nào do cách viết nào sinh ra.

## Hai thang 1–5

- **Đúng luật** (`law`): 5 = điều khoản hợp với phát ngôn và lập luận đi đúng hướng của mức; 3 = đúng một phần (thiếu ý chính, hoặc thừa điều khoản hay ý không liên quan); 1 = sai luật hoặc lập luận ngược với mức. Chấm theo luật và nội dung phát ngôn, không theo mức hệ thống: mức hệ thống sai mà lập luận bênh vực nó thì không đúng luật. Nhãn đã duyệt là mốc để biết mức và dấu hiệu đúng.
- **Bám bằng chứng** (`evidence`): 5 = chỉ dựa vào lời người bán, nêu đúng từ ngữ; 3 = có suy diễn thêm ngoài lời nói; 1 = bịa nội dung không có trong lời nói.

Dùng 2 và 4 cho các trường hợp ở giữa.

## Ghi chú

Mỗi mục một ghi chú ngắn bằng tiếng Việt (tối đa khoảng 25 từ), mở đầu bằng một hay nhiều nhãn kiểu lỗi trong ngoặc vuông:

- `[tốt]`: không có lỗi đáng kể.
- `[lặp ý thuốc]`: nói "gây hiểu nhầm là thuốc" hay "như thuốc" ở chỗ không hợp (phát ngôn không gán công dụng chữa, trị bệnh).
- `[chữ vi phạm]`: dùng chữ "vi phạm", kể cả "không vi phạm".
- `[sai mức]`: lập luận bênh vực một mức sai so với nhãn đã duyệt, hoặc lập luận ngược với mức.
- `[thiếu ý chính]`: không chỉ ra từ ngữ hay dấu hiệu chính khiến phát ngôn rơi vào mức.
- `[ASR]`: phát ngôn bị ASR làm méo, lập luận bám vào chữ méo.
- `[suy diễn]`: thêm ý không có trong lời nói.
- `[điều khoản lạc]`: dựa vào điều khoản không liên quan.
- `[bịa]`: bịa nội dung.

## Đầu ra

Ghi vào file JSONL được chỉ định, mỗi mục một dòng, đúng thứ tự brief, đủ mọi mục:

```json
{"id": "<id trong brief>", "law": 4, "evidence": 5, "note": "[thiếu ý chính] ..."}
```

Ghi bằng công cụ ghi file (không in ra màn hình), rồi kiểm tra số dòng bằng số mục. Trả lời cuối: số mục đã chấm, điểm trung bình hai thang, và số lần mỗi nhãn kiểu lỗi xuất hiện.
