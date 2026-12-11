# vercel-nedo

Interactive cloth simulation with [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) and Three.js. It runs [NeDO](https://zhoujingyu.com/nedo/) from NVIDIA and Dalian University of Technology in the browser using WebGPU.

Live: [vercel-nedo.vercel.app](https://vercel-nedo.vercel.app)

![White Canvas Chore Coat dragged in real-time WebGPU cloth simulation](./preview.gif)

## Features

- Six sewn garments hang under gravity. The solver checks for contact as the fabric folds over itself.
- Hover to stir the fabric, drag to fold it, or double-click a garment to reset it. Click the Vercel mark to reset all six.
- WGSL compute shaders run the pretrained NeDO model on the GPU. Pointer picking uses asynchronous position snapshots.
- Plain static HTML bundled with `esbuild` (~435 KB gzipped JS + 227 KB weights).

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
- WebGPU implementation and Three.js integration: [NeDO Web Sim](https://github.com/scottstts/NeDO-Web-Sim) by [@scottstts](https://github.com/scottstts).
- Code in this repository is licensed under Apache-2.0. Per [upstream guidance](https://github.com/zhojyu/nedo/issues/3), the bundled pretrained checkpoint (`public/nedo-cloth-f16.nedw`) is for non-commercial research use only.
