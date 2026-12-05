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
| `scripts/deploy_space.py` | Build + tạo Space + đặt secret + upload, chỉ dùng `python.exe` |

---

## Bước 0. Chuẩn bị (làm 1 lần)

1. **Key Gemini mới.** Vào https://aistudio.google.com/apikey, xóa key cũ, tạo
   key mới. Nên tạo trong một Google Cloud project **không gắn thẻ thanh
   toán**: khi đó key chỉ dùng được free tier, người lạ có spam Space thì cũng
   không thể phát sinh hóa đơn. Dán key vào file `.env` trên máy.
2. **Token Hugging Face có quyền ghi.** Vào https://huggingface.co/settings/tokens,
   tạo token loại **Write**.
3. **Cài thư viện Hugging Face** (trong venv của project):
   ```powershell
   python -m pip install -U huggingface_hub
   ```
   > Luôn dùng `python -m pip`, không gõ `pip` hay `hf` trực tiếp: Smart App
   > Control của Windows chặn `pip.exe` và `hf.exe`, nhưng không chặn `python.exe`.
   > Token sẽ được hỏi ở Bước 3.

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
python -m pip install gradio
python space_app.py
```

Mở http://127.0.0.1:7860, kiểm tra tab *Kết quả mẫu* có video, rồi thử upload
một clip ngắn ở tab *Thử trực tiếp*. Ở máy bạn nó sẽ chạy nhanh hơn trên Space.
Xong thì `Ctrl+C` và `cd ..\..` để quay về thư mục project.

## Bước 3. Tạo Space và upload

```powershell
python scripts/deploy_space.py --set-secret
```

Script này làm hết trong một lần: build `dist/hf_space`, tạo Space
`Loinhoi/ai-dubbing-en-vi` (CPU free), copy `GEMINI_API_KEY` từ file `.env`
vào Secrets của Space, rồi upload. Lần đầu nó sẽ hỏi HF token (dán vào, chữ
không hiện ra là bình thường).

## Bước 4. Kiểm tra key trên Space

Nếu đã chạy `--set-secret` ở Bước 3 thì bỏ qua bước này. Muốn tự thêm bằng tay:
trang Space → **Settings** → **Variables and secrets** → **New secret**, tên
`GEMINI_API_KEY`, giá trị là key mới, rồi **Restart Space**. Tuyệt đối không
đưa key vào file nào trong `dist/` hay `deploy/`.

## Bước 5. Chờ build và kiểm tra

- Tab **Logs** của Space hiện quá trình build. Lần đầu mất khoảng 10-15 phút vì
  phải cài torch, demucs, vieneu. Xem trạng thái từ terminal:
  ```powershell
  python scripts/deploy_space.py --logs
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
python scripts/deploy_space.py
```

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| "Space chưa có GEMINI_API_KEY" | Thiếu secret ở Bước 4, hoặc chưa Restart |
| Build lỗi ở `torch` / `vieneu` | Mở tab Logs của Space, copy phần lỗi cuối gửi để sửa `requirements.txt` |
| `pip.exe` / `hf.exe` bị chặn (Application Control) | Dùng `python -m pip ...` và `python scripts/deploy_space.py` |
| Chạy quá lâu hoặc bị ngắt | Clip quá dài hoặc nhiều chữ, thử clip ngắn hơn |
| Space "Sleeping" | Space miễn phí tự ngủ khi lâu không ai dùng, bấm vào là tự bật lại (mất 1-2 phút) |
| QC FAIL ở tab live | Bình thường với cấu hình CPU nhẹ. Kết quả chuẩn nằm ở tab mẫu |
