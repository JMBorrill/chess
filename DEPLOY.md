# Deploying Play Josh in a portfolio

`npm run package` builds `release/play-josh-<version>.zip`. It contains a
self-contained static folder (`play-josh/`). All asset paths are relative, so
the folder works from any sub-path, e.g. `https://example.com/projects/play-josh/`.

## Hosting requirements

- **Static files only.** No server code, no API keys. Inference and the engine run in Web Workers on the visitor's device.
- **WASM MIME type.** `.wasm` must be served as `application/wasm`. Netlify, Vercel, GitHub Pages, Cloudflare Pages and S3/CloudFront do this by default.
- **No special headers.** COOP/COEP aren't needed: Stockfish is the single-threaded build and ONNX Runtime runs single-threaded.
- **Compression.** Serve with gzip or brotli. The download is ~10.5 MB gzipped (Stockfish 5.6 MB, ONNX Runtime 3.1 MB, model 1.7 MB, app 0.1 MB).
- **Caching.**
  - `assets/*` filenames are content-hashed, so cache them long-term (`immutable`).
  - Cache `engine/*` and `models/*` with revalidation.
- **Updating the model.** To ship a new model, replace `models/josh-policy.onnx`, `profile.json` and `calibration.json` together (re-run `training/pipeline.sh` first).

## Embedding

Option 1: link to the folder.

Option 2: embed it as an iframe:

```html
<iframe src="/projects/play-josh/" title="Play Josh: chess against my AI twin"
        style="width:100%;max-width:560px;aspect-ratio:9/16;border:0;border-radius:12px"
        loading="lazy"></iframe>
```

`loading="lazy"` delays the ~10 MB download until the iframe scrolls into view.

## Compatibility

Verified in Chromium (desktop, and Android emulation with 4× CPU throttling) with no page errors.

- **Needs:** WebAssembly SIMD and module Web Workers, i.e. Chrome/Edge 91+, Firefox 89+, Safari 16.4+.
- **Not verified:** Safari/iOS wasn't tested in the build environment. Check it once on a real iPhone after deploying.

## Licence

GPL-3.0-or-later. The page bundles Stockfish and chessground, which are GPL-3.0. Link to the source repository from the page or the portfolio entry.
