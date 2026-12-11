# vercel-nedo

Interactive WebGPU cloth showcase built on [NeDO](https://zhoujingyu.com/nedo/) (Neural Deformable Optimizer, NVIDIA & Dalian University of Technology) and Three.js `WebGPURenderer`.

Live: [vercel-nedo.vercel.app](https://vercel-nedo.vercel.app)

![White Canvas Chore Coat dragged in real-time WebGPU cloth simulation](./preview.gif)

## Features

- Six procedural 3D sewn garments hanging under gravity with penetration-free Divide-and-Truncate (DAT) self-contact.
- Hover to disturb the fabric with a localized wake, drag to pinch and fold, double-click a garment (or click the top mark) to reset.
- Runs the pretrained 114K-parameter NeDO FP16 checkpoint (`public/nedo-cloth-f16.nedw`) directly on the GPU via WGSL compute shaders with zero CPU readback.
- Plain static HTML bundled with `esbuild` (~444 KB gzipped JS + 227 KB weights).

## Usage

Requires a browser with WebGPU enabled (Chrome, Edge, or Safari 26+).

```bash
pnpm install
pnpm run build
pnpm run serve
```

Open `http://127.0.0.1:4173/`.

## Credits & License

- Solver research and pretrained weights: [NeDO](https://github.com/zhojyu/nedo) (Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, Anka He Chen).
- WebGPU WGSL runtime: [`nedo-web-sim`](https://github.com/scottstts/NeDO-Web-Sim).
- Code in this repository is licensed under Apache-2.0. Per [upstream guidance](https://github.com/zhojyu/nedo/issues/3), the bundled pretrained checkpoint (`public/nedo-cloth-f16.nedw`) is for non-commercial research use only.
