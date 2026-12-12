import * as esbuild from 'esbuild';
import { copyFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.join(__dirname, 'dist');
const isWatch = process.argv.includes('--watch');

const threeWebGpuPath = path.join(__dirname, 'node_modules/three/build/three.webgpu.js');

const nedoBundlePlugin = {
  name: 'nedo-bundle-optimize',
  setup(build) {
    // Deduplicate bare "three" imports into three/webgpu so three.module.js is not bundled twice (~163 KB savings)
    build.onResolve({ filter: /^three$/ }, () => ({ path: threeWebGpuPath }));

    // Strip nedo-web-sim's 5.5 MB multi-checkpoint inline weights bundle in favor of the 227 KB static file
    build.onResolve({ filter: /^\.\/weights\/index\.js$/ }, (args) => {
      if (args.importer.includes('nedo-web-sim')) {
        return { path: path.join(__dirname, 'src/lib/weightsStub.ts') };
      }
      return null;
    });
    build.onResolve({ filter: /^node:fs\/promises$/ }, () => ({
      path: path.join(__dirname, 'src/lib/emptyFsShim.ts'),
    }));
  },
};

async function copyStaticAssets() {
  await mkdir(distDir, { recursive: true });
  await Promise.all([
    copyFile(path.join(__dirname, 'index.html'), path.join(distDir, 'index.html')),
    copyFile(path.join(__dirname, 'src/styles.css'), path.join(distDir, 'styles.css')),
    copyFile(
      path.join(__dirname, 'public/nedo-cloth-f16.nedw'),
      path.join(distDir, 'nedo-cloth-f16.nedw'),
    ),
    copyFile(path.join(__dirname, 'public/og.png'), path.join(distDir, 'og.png')),
  ]);
}

const buildOptions = {
  entryPoints: [path.join(__dirname, 'src/main.ts')],
  outfile: path.join(distDir, 'app.js'),
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: ['es2022'],
  minify: !isWatch,
  sourcemap: isWatch,
  metafile: true,
  plugins: [nedoBundlePlugin],
};

const t0 = performance.now();
await copyStaticAssets();

if (isWatch) {
  const ctx = await esbuild.context(buildOptions);
  await ctx.watch();
  console.log('Watching src/ -> dist/ ...');
} else {
  const result = await esbuild.build(buildOptions);
  const ms = Math.round(performance.now() - t0);
  const outBytes = result.metafile.outputs['dist/app.js']?.bytes ?? 0;
  console.log(`Built dist/app.js (${(outBytes / 1024).toFixed(1)} KB) in ${ms} ms`);
}
