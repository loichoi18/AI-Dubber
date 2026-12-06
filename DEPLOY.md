# Publishing the demo

The project is shown in two free places:

| Where | What it is | Cost |
|---|---|---|
| **GitHub Pages** (`docs/`) | Showcase page: before/after clips, quality numbers, design notes | free |
| **Google Colab** (`notebooks/AI_Dubber_Colab.ipynb`) | Runs the full pipeline on a free T4 GPU with your own video | free (needs a free Gemini key) |

Why not a live web app: Hugging Face now requires a PRO subscription to host
Gradio or Docker Spaces, even on the free CPU tier. The Gradio app in
`deploy/hf_space/` still works and can be published with
`python scripts/deploy_space.py --set-secret` on a PRO account.

---

## 1. Turn on GitHub Pages (once)

Repository **Settings → Pages → Build and deployment**:
Source **Deploy from a branch**, branch **main**, folder **/docs**, then **Save**.
After a minute the page is live at https://loichoi18.github.io/AI-Dubber/.

## 2. Make a sample clip in Colab

Local Windows machines with Smart App Control block VieNeu's DLLs, so samples
are rendered in Colab, where everything runs on Linux.

1. Open the notebook from the badge in `README.md`.
2. **Runtime → Change runtime type → T4 GPU**.
3. Add `GEMINI_API_KEY` in the 🔑 Secrets panel (left sidebar). Optional:
   `HF_TOKEN` for pyannote diarization.
4. Run cells 1-5. In cell 3, upload the clip (45 s or less works best) and set
   the start time. In cell 4 pick the number of speakers.
5. If the result looks and sounds right, run cell 7. It downloads
   `<name>.zip` with `<name>_en.mp4`, `<name>_vi.mp4` and `<name>_qc.json`,
   and prints a line for `samples.json`.

## 3. Put the sample on the page

All in the GitHub web interface, no local copy needed:

1. Open `docs/media/` in the repo → **Add file → Upload files** → drop the three
   files from the zip → **Commit changes**.
2. Open `docs/media/samples.json` → ✏️ edit → add the printed line, e.g.
   ```json
   [
     {"name": "nasa_minute", "title": "NASA Minute", "credit": "Video: NASA (public domain)"}
   ]
   ```
   → **Commit changes**.

The page picks the clip up on the next refresh (Pages redeploys in about a minute).

## Notes

- **Gemini free tier** is small: about 20 requests a day per text model and
  around 10 for TTS models, reset at midnight Pacific time. One 45-second clip
  uses roughly 5-10 requests. The Colab notebook uses the reader's own key, so
  visitors never spend yours.
- **Copyright:** only publish clips you are allowed to share: your own
  recordings, public-domain footage (most NASA video) or CC-BY material with
  credit (for example Blender's *Tears of Steel*). TED talks are CC BY-NC-ND,
  which forbids derivatives such as dubs.
- Keep sample files small (under about 25 MB each) so the page loads quickly.
