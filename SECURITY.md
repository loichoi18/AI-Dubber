# Security

## Reporting a problem

If you find a vulnerability, please email luongbadung1@gmail.com instead of
opening a public issue. I will reply within a week.

## How secrets are handled

- API keys are read from environment variables or a local `.env` file, which
  is gitignored. `.env.example` holds names only, never values.
- Every log line passes through `app/core/logging.py::redact`, which masks
  Gemini, OpenAI, Anthropic, Hugging Face and generic key/token patterns and
  strips home-directory paths.
- The Colab notebook keeps keys in memory only and passes them to the pipeline
  as environment variables; nothing is written to disk.
- Every push is scanned with gitleaks (`.github/workflows/secret-scan.yml`).

## Running untrusted input

The pipeline only ever calls FFmpeg with an argument list (never a shell
string), loads YAML with `safe_load`, and pins the one model fetched through
`torch.hub` (Silero VAD) to a release tag. Media files are probed by ffprobe
before anything else touches them; even so, treat video from unknown sources
as untrusted and run the pipeline in a sandbox (Colab, a container) rather
than on a machine holding sensitive data.
