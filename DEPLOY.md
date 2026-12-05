# Deploy lên Hugging Face Spaces (bản demo portfolio)

Mục tiêu: một trang web công khai để nhà tuyển dụng bấm vào là xem được kết quả,
và thử lồng tiếng một clip ngắn. Chạy trên **CPU miễn phí** của Hugging Face,
không tốn tiền.

Space gồm 2 tab:

- **Kết quả mẫu**: video trước/sau do bạn render sẵn trên máy (RTX 4050, cấu
  hình đầy đủ). Đây là phần người xem thấy đầu tiên, nên chọn clip đẹp nhất.
- **Thử trực tiếp**: người xem upload clip tối đa 45 giây, Space tự lồng tiếng
  bằng cấu hình nhẹ (Whisper `small`, diarization spectral). Mất khoảng 2-5 phút.

Các file liên quan:

| File | Vai trò |
|---|---|
| `deploy/hf_space/space_app.py` | Giao diện Gradio |
| `deploy/hf_space/configs/space.yaml` | Cấu hình cho CPU |
| `deploy/hf_space/requirements.txt`, `packages.txt` | Thư viện Python và gói hệ thống |
| `deploy/hf_space/README.md` | Thông tin Space (tiêu đề, phiên bản Gradio, Python) |
| `scripts/make_space_sample.py` | Render video mẫu trên máy bạn |
| `scripts/build_space.py` | Gộp mọi thứ vào `dist/hf_space/` để upload |

---

## Bước 0. Chuẩn bị (làm 1 lần)

1. **Key Gemini mới.** Vào https://aistudio.google.com/apikey, xóa key cũ, tạo
   key mới. Nên tạo trong một Google Cloud project **không gắn thẻ thanh
   toán**: khi đó key chỉ dùng được free tier, người lạ có spam Space thì cũng
   không thể phát sinh hóa đơn. Dán key vào file `.env` trên máy.
2. **Token Hugging Face có quyền ghi.** Vào https://huggingface.co/settings/tokens,
   tạo token loại **Write**.
3. **Cài CLI của Hugging Face** (trong venv của project):
   ```powershell
   pip install -U huggingface_hub
   hf auth login
   ```
   Dán token Write vào khi được hỏi.

## Bước 1. Render video mẫu trên máy

Chọn 1-2 clip tiếng Anh dài 30-60 giây, có 2 người nói càng tốt. **Chú ý bản
quyền** vì Space là công khai. Nên dùng:

- video bạn tự quay, hoặc
- phim mở của Blender như *Tears of Steel* hay *Sintel* (giấy phép CC-BY, chỉ cần ghi
  nguồn), hoặc
- clip public domain (ví dụ NASA).

Không nên dùng clip phim, show truyền hình hay YouTuber khác.

```powershell
python scripts/make_space_sample.py tears_of_steel.mp4 --name tears_of_steel --start 120 --max-seconds 50 --min-speakers 2 --max-speakers 2
```

Script sẽ cắt clip, chạy pipeline đầy đủ trên GPU, rồi tạo 3 file trong
`deploy/hf_space/examples/`: `tears_of_steel_en.mp4`, `tears_of_steel_vi.mp4`,
`tears_of_steel_qc.json`.

Mở file `_vi.mp4` ra xem. Nếu QC báo **FAIL** hoặc nghe chưa ổn, thử đoạn khác
(`--start` khác) trước khi đưa lên. Đây là bộ mặt của project.

> Nếu dùng phim Blender, thêm 1 dòng ghi nguồn vào `deploy/hf_space/README.md`,
> ví dụ: *Sample clip: Tears of Steel (CC) Blender Foundation, mango.blender.org*.

## Bước 2. Thử Space ngay trên máy (khuyên làm)

```powershell
python scripts/build_space.py
cd dist\hf_space
pip install gradio
python space_app.py
```

Mở http://127.0.0.1:7860, kiểm tra tab *Kết quả mẫu* có video, rồi thử upload
một clip ngắn ở tab *Thử trực tiếp*. Ở máy bạn nó sẽ chạy nhanh hơn trên Space.
Xong thì `Ctrl+C` và `cd ..\..` để quay về thư mục project.

## Bước 3. Tạo Space và upload

```powershell
python scripts/build_space.py
hf repos create Loinhoi/ai-dubbing-en-vi --type space --sdk gradio --flavor cpu-basic
hf upload Loinhoi/ai-dubbing-en-vi dist\hf_space . --type space
```

(Nếu lệnh `repos create` báo lỗi, tạo bằng giao diện web cũng được:
https://huggingface.co/new-space, chọn SDK **Gradio**, phần cứng
**CPU basic (free)**, rồi chạy lại lệnh `hf upload`.)

## Bước 4. Thêm key vào Space

Vào trang Space → **Settings** → **Variables and secrets** → **New secret**:

| Name | Value |
|---|---|
| `GEMINI_API_KEY` | key Gemini mới ở Bước 0 |

Bấm **Restart Space** sau khi thêm. Tuyệt đối không đưa key vào file nào trong
`dist/` hay `deploy/`.

## Bước 5. Chờ build và kiểm tra

- Tab **Logs** của Space hiện quá trình build. Lần đầu mất khoảng 10-15 phút vì
  phải cài torch, demucs, vieneu. Xem từ terminal cũng được:
  ```powershell
  hf spaces logs Loinhoi/ai-dubbing-en-vi --build --tail 50
  ```
- Lần chạy thử đầu tiên sẽ chậm hơn vì Space phải tải model Whisper và VieNeu.
- Kiểm tra: tab *Kết quả mẫu* phát được video, tab *Thử trực tiếp* lồng tiếng
  được clip 20-30 giây.

## Bước 6. Gắn vào portfolio

- Thêm link Space vào đầu `README.md` của project và vào CV/LinkedIn.
- Khi đã push code lên GitHub, sửa dòng `Source code:` trong
  `deploy/hf_space/README.md` và link GitHub trong `space_app.py` thành link
  repo thật, rồi build + upload lại (Bước 3, bỏ lệnh `repo create`).

---

## Cập nhật sau này

Mỗi lần sửa code hoặc thêm video mẫu:

```powershell
python scripts/build_space.py
hf upload Loinhoi/ai-dubbing-en-vi dist\hf_space . --type space
```

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Space chưa có GEMINI_API_KEY" | Thiếu secret ở Bước 4, hoặc chưa Restart |
| Build lỗi ở `torch` / `vieneu` | Chạy `hf spaces logs ... --build --tail 50`, gửi phần lỗi để sửa `requirements.txt` |
| Chạy quá lâu hoặc bị ngắt | Clip quá dài hoặc nhiều chữ, thử clip ngắn hơn |
| Space "Sleeping" | Space miễn phí tự ngủ khi lâu không ai dùng, bấm vào là tự bật lại (mất 1-2 phút) |
| QC FAIL ở tab live | Bình thường với cấu hình CPU nhẹ. Kết quả chuẩn nằm ở tab mẫu |
