import * as THREE from 'three';

/**
 * Generates a WebGPU-native equirectangular dark-room fashion studio environment map
 * (zero WebGL ShaderMaterial / PMREMGenerator incompatibility).
 * Three.js WebGPURenderer natively prefilters EquirectangularReflectionMapping textures
 * on the GPU for physically based strip-softbox reflections across quilted nylon,
 * heavy canvas, cotton jersey, and ribbed knitwear.
 */
export function createDarkStudioEnvironment(): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  // Pitch-black studio enclosure so shadow troughs remain deep obsidian
  ctx.fillStyle = '#030305';
  ctx.fillRect(0, 0, w, h);

  const drawSoftbox = (
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    inner: string,
    mid: string,
  ) => {
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(1, ry / rx);
    const grad = ctx.createRadialGradient(0, 0, 0, 0, 0, rx);
    grad.addColorStop(0, inner);
    grad.addColorStop(0.55, mid);
    grad.addColorStop(1, 'rgba(3, 3, 5, 0)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(0, 0, rx, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  };

  // Left vertical grazing strip softbox
  drawSoftbox(w * 0.22, h * 0.42, 46, 92, 'rgba(235, 240, 250, 0.95)', 'rgba(180, 190, 210, 0.35)');
  // Rear-right rim strip softbox (carves crisp luminous edges on black cloth)
  drawSoftbox(w * 0.78, h * 0.38, 38, 86, 'rgba(220, 232, 255, 0.90)', 'rgba(140, 160, 200, 0.30)');
  // Soft overhead silk diffuser
  drawSoftbox(w * 0.50, h * 0.14, 115, 36, 'rgba(185, 192, 205, 0.52)', 'rgba(90, 96, 110, 0.18)');

  const tex = new THREE.CanvasTexture(canvas);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
