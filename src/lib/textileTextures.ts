import * as THREE from 'three';
import type { StoreProduct } from './products';

export interface GarmentTextureSet {
  readonly map: THREE.CanvasTexture;
  readonly normalMap: THREE.CanvasTexture;
  readonly roughnessMap: THREE.CanvasTexture;
}

const LOGICAL_W = 2048;
const LOGICAL_H = 1024;
const TORSO_W_LOGICAL = 820;

type SwatchKind = 'quilted' | 'rib' | 'sweater' | 'canvas-white' | 'canvas-black' | 'jersey';

interface FabricSwatch {
  albedoTile: HTMLCanvasElement;
  normalTex: THREE.CanvasTexture;
  roughTex: THREE.CanvasTexture;
  tileSize: number;
}

const swatchCache = new Map<string, FabricSwatch>();

function hash2(x: number, y: number): number {
  const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return s - Math.floor(s);
}

/**
 * Builds and caches a tiny repeating fabric swatch (64-112 px).
 * Normal and roughness maps stay as repeating GPU textures (< 50 KB each) instead of
 * allocating 12 full 2048x1024 RGBA8 maps (~128 MiB VRAM saved, critical for iOS Safari).
 */
function getFabricSwatch(kind: SwatchKind, normalStrength: number): FabricSwatch {
  const key = `${kind}:${normalStrength.toFixed(2)}`;
  const cached = swatchCache.get(key);
  if (cached) return cached;

  const size = kind === 'quilted' ? 112 : kind === 'sweater' ? 100 : 64;
  const height = new Float32Array(size * size);

  const albedoTile = document.createElement('canvas');
  albedoTile.width = size;
  albedoTile.height = size;
  const aCtx = albedoTile.getContext('2d')!;
  const aImg = aCtx.createImageData(size, size);
  const aData = aImg.data;

  const roughTile = document.createElement('canvas');
  roughTile.width = size;
  roughTile.height = size;
  const rCtx = roughTile.getContext('2d')!;
  const rImg = rCtx.createImageData(size, size);
  const rData = rImg.data;

  const baseRGB: [number, number, number] =
    kind === 'canvas-white'
      ? [234, 232, 226]
      : kind === 'sweater'
        ? [33, 35, 39]
        : kind === 'quilted' || kind === 'rib'
          ? [19, 20, 24]
          : kind === 'canvas-black'
            ? [19, 20, 23]
            : [17, 18, 21];

  const baseRough =
    kind === 'quilted'
      ? 96
      : kind === 'rib'
        ? 222
        : kind === 'sweater'
          ? 236
          : kind === 'canvas-white' || kind === 'canvas-black'
            ? 218
            : 230;

  for (let y = 0; y < size; y++) {
    const row = y * size;
    for (let x = 0; x < size; x++) {
      const idx = row + x;
      const p = idx * 4;
      const grain = (hash2(x, y) - 0.5) * 0.16;

      let hVal = 0;
      let shadeDelta = 0;
      let roughVal = baseRough;

      if (kind === 'quilted') {
        const pitch = 56;
        const q1 = ((x + y) % pitch) / pitch;
        const q2 = ((x - y + 512) % pitch) / pitch;
        const pillow = Math.pow(Math.sin(q1 * Math.PI) * Math.sin(q2 * Math.PI), 0.52);
        const rip = (x % 6 === 0 || y % 6 === 0 ? 0.045 : 0) + grain * 0.05;
        hVal = pillow * 1.55 + rip;
        shadeDelta = (pillow - 0.55) * 6.5;
        roughVal = Math.round(92 + (1 - pillow) * 48);
      } else if (kind === 'rib') {
        const rib = Math.sin((x / 8) * Math.PI * 2);
        hVal = rib * 0.34 + grain * 0.12;
        shadeDelta = rib * 2.4 - 4.0;
      } else if (kind === 'sweater') {
        const pitch = 10;
        const ribPhase = (x / pitch) * Math.PI * 2;
        const rib = Math.cos(ribPhase) * 0.5 + 0.5;
        const knitLoop =
          Math.sin((y / 6) * Math.PI * 2 + (Math.sin(ribPhase) > 0 ? 0.5 : -0.5)) * 0.14;
        const wash = (hash2(Math.floor(x / 10), Math.floor(y / 10)) - 0.5) * 4.5;
        hVal = rib * 0.94 + knitLoop + grain * 0.15;
        shadeDelta = (rib - 0.5) * 14.0 + wash + grain * 3.5;
        roughVal = Math.round(238 - rib * 12);
      } else if (kind === 'canvas-white' || kind === 'canvas-black') {
        const warp = Math.sin((x / 4) * Math.PI * 2);
        const weft = Math.sin((y / 4) * Math.PI * 2);
        const slub = (hash2(Math.floor(x / 8), Math.floor(y / 2)) - 0.5) * 0.14;
        hVal = warp * 0.13 + weft * 0.13 + slub + grain * 0.14;
        shadeDelta = (warp + weft) * (kind === 'canvas-white' ? 1.0 : 0.85) + slub * 2.4;
        roughVal = baseRough + Math.round(grain * 14);
      } else {
        const knitX = Math.sin((x / 4) * Math.PI * 2);
        const knitY = Math.sin((y / 4) * Math.PI * 2);
        hVal = knitX * 0.09 + knitY * 0.11 + grain * 0.12;
        shadeDelta = (knitX + knitY) * 0.45 + grain * 1.6;
        roughVal = baseRough + Math.round(grain * 10);
      }

      height[idx] = hVal;
      aData[p] = Math.max(0, Math.min(255, Math.round(baseRGB[0] + shadeDelta)));
      aData[p + 1] = Math.max(0, Math.min(255, Math.round(baseRGB[1] + shadeDelta)));
      aData[p + 2] = Math.max(0, Math.min(255, Math.round(baseRGB[2] + shadeDelta)));
      aData[p + 3] = 255;

      const rv = Math.max(60, Math.min(250, roughVal));
      rData[p] = rv;
      rData[p + 1] = rv;
      rData[p + 2] = rv;
      rData[p + 3] = 255;
    }
  }
  aCtx.putImageData(aImg, 0, 0);
  rCtx.putImageData(rImg, 0, 0);

  const normalTile = document.createElement('canvas');
  normalTile.width = size;
  normalTile.height = size;
  const nCtx = normalTile.getContext('2d')!;
  const nImg = nCtx.createImageData(size, size);
  const nData = nImg.data;

  for (let y = 0; y < size; y++) {
    const ym = (y - 1 + size) % size;
    const yp = (y + 1) % size;
    const row = y * size;
    const rowM = ym * size;
    const rowP = yp * size;
    for (let x = 0; x < size; x++) {
      const xm = (x - 1 + size) % size;
      const xp = (x + 1) % size;

      const dx = (height[row + xp] - height[row + xm]) * normalStrength;
      const dy = (height[rowP + x] - height[rowM + x]) * normalStrength;

      let nx = -dx;
      let ny = dy;
      let nz = 1.0;
      const invLen = 1 / Math.hypot(nx, ny, nz);
      nx *= invLen;
      ny *= invLen;
      nz *= invLen;

      const p = (row + x) * 4;
      nData[p] = Math.round((nx * 0.5 + 0.5) * 255);
      nData[p + 1] = Math.round((ny * 0.5 + 0.5) * 255);
      nData[p + 2] = Math.round((nz * 0.5 + 0.5) * 255);
      nData[p + 3] = 255;
    }
  }
  nCtx.putImageData(nImg, 0, 0);

  const repX = LOGICAL_W / size;
  const repY = LOGICAL_H / size;

  const normalTex = new THREE.CanvasTexture(normalTile);
  normalTex.wrapS = THREE.RepeatWrapping;
  normalTex.wrapT = THREE.RepeatWrapping;
  normalTex.repeat.set(repX, repY);
  normalTex.anisotropy = 4;
  normalTex.needsUpdate = true;

  const roughTex = new THREE.CanvasTexture(roughTile);
  roughTex.wrapS = THREE.RepeatWrapping;
  roughTex.wrapT = THREE.RepeatWrapping;
  roughTex.repeat.set(repX, repY);
  roughTex.anisotropy = 4;
  roughTex.needsUpdate = true;

  const swatch: FabricSwatch = { albedoTile, normalTex, roughTex, tileSize: size };
  swatchCache.set(key, swatch);
  return swatch;
}

function drawVercelTriangle(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  size: number,
  color: string,
  aspectX: number,
  strokeOnly = false,
  lineWidth = 3,
): void {
  const h = size * 0.8660254;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.scale(aspectX, 1);
  ctx.beginPath();
  ctx.moveTo(0, -h * 0.58);
  ctx.lineTo(size * 0.5, h * 0.42);
  ctx.lineTo(-size * 0.5, h * 0.42);
  ctx.closePath();
  if (strokeOnly) {
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineJoin = 'miter';
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
  ctx.restore();
}

/**
 * Generates PBR textile maps per garment:
 * - Albedo atlas: 2048x1024 on desktop, 1024x512 on mobile (4x lower mobile VRAM)
 * - Normal & roughness maps: shared repeating 64-112 px swatches (~99% lower VRAM)
 */
export function createGarmentTextures(
  product: StoreProduct,
  compactMobile = false,
  iosLite = false,
): GarmentTextureSet {
  const texW = iosLite ? 768 : compactMobile ? 1024 : 2048;
  const texH = iosLite ? 384 : compactMobile ? 512 : 1024;
  const scale = texW / LOGICAL_W;

  const albedoCanvas = document.createElement('canvas');
  albedoCanvas.width = texW;
  albedoCanvas.height = texH;
  const aCtx = albedoCanvas.getContext('2d')!;

  const isWhite = product.theme === 'chore-white';
  const isQuilted = product.theme === 'vrc-quilted';
  const isSweater = product.theme === 'lil-pix-sweater';
  const isChore = product.theme === 'chore-black' || product.theme === 'chore-white';

  const torsoPxPerMeterX = (0.39 * LOGICAL_W) / (0.58 * product.widthMeters);
  const torsoPxPerMeterY = LOGICAL_H / product.heightMeters;
  const uvAspectX = torsoPxPerMeterX / torsoPxPerMeterY;

  const swatchKind: SwatchKind = isQuilted
    ? 'quilted'
    : isSweater
      ? 'sweater'
      : isWhite
        ? 'canvas-white'
        : isChore
          ? 'canvas-black'
          : 'jersey';

  const primarySwatch = getFabricSwatch(swatchKind, product.visual.normalStrength);

  // Draw all albedo content in unified 2048x1024 logical coordinates scaled to texW x texH
  aCtx.save();
  aCtx.scale(scale, scale);

  const primaryPat = aCtx.createPattern(primarySwatch.albedoTile, 'repeat');
  if (primaryPat) {
    aCtx.fillStyle = primaryPat;
    aCtx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
  }

  if (isQuilted) {
    const ribSwatch = getFabricSwatch('rib', 0.7);
    const ribPat = aCtx.createPattern(ribSwatch.albedoTile, 'repeat');
    if (ribPat) {
      aCtx.fillStyle = ribPat;
      const hemY = Math.round(LOGICAL_H * 0.895);
      const cuffY = Math.round(LOGICAL_H * 0.855);
      aCtx.fillRect(0, hemY, TORSO_W_LOGICAL * 2, LOGICAL_H - hemY);
      aCtx.fillRect(TORSO_W_LOGICAL * 2, cuffY, LOGICAL_W - TORSO_W_LOGICAL * 2, LOGICAL_H - cuffY);
    }
  }

  const frontCx = TORSO_W_LOGICAL * 0.5;
  const backCx = TORSO_W_LOGICAL * 1.5;
  const sleeveFrontCx = 1745;

  const drawTextTrueAspect = (
    text: string,
    cx: number,
    cy: number,
    font: string,
    fillOrStroke: string,
    strokeWidth = 0,
  ) => {
    aCtx.save();
    aCtx.translate(cx, cy);
    aCtx.scale(uvAspectX, 1);
    aCtx.font = font;
    aCtx.textAlign = 'center';
    if (strokeWidth > 0) {
      aCtx.strokeStyle = fillOrStroke;
      aCtx.lineWidth = strokeWidth;
      aCtx.strokeText(text, 0, 0);
    } else {
      aCtx.fillStyle = fillOrStroke;
      aCtx.fillText(text, 0, 0);
    }
    aCtx.restore();
  };

  if (product.theme === 'vrc-quilted') {
    const drawRacingPanel = (cx: number, isFront: boolean) => {
      aCtx.save();
      aCtx.strokeStyle = 'rgba(244, 246, 250, 0.94)';
      aCtx.lineWidth = 6.5;

      aCtx.beginPath();
      aCtx.moveTo(cx - 175, 96);
      aCtx.lineTo(cx - 355, 368);
      aCtx.moveTo(cx + 175, 96);
      aCtx.lineTo(cx + 355, 368);
      aCtx.stroke();

      aCtx.beginPath();
      aCtx.moveTo(cx - 385, 628);
      aCtx.lineTo(cx + 385, 628);
      aCtx.stroke();

      if (isFront) {
        aCtx.fillStyle = '#0a0b0d';
        aCtx.fillRect(cx - 11, 56, 22, 876);
        aCtx.strokeStyle = 'rgba(186, 194, 206, 0.45)';
        aCtx.lineWidth = 2.4;
        aCtx.setLineDash([4, 6]);
        aCtx.beginPath();
        aCtx.moveTo(cx, 62);
        aCtx.lineTo(cx, 926);
        aCtx.stroke();
        aCtx.setLineDash([]);

        drawTextTrueAspect(
          'Vercel',
          cx - 155,
          305,
          '600 30px system-ui, -apple-system, sans-serif',
          'rgba(244, 246, 250, 0.94)',
        );
        drawTextTrueAspect(
          'INFRASTRUCTURE',
          cx + 165,
          305,
          '500 18px ui-monospace, SFMono-Regular, monospace',
          'rgba(218, 224, 234, 0.86)',
        );
        drawTextTrueAspect(
          'VRC',
          cx,
          490,
          'italic 700 100px system-ui, -apple-system, sans-serif',
          'rgba(248, 250, 252, 0.95)',
          4.2,
        );
        drawTextTrueAspect(
          'VERCEL RACING CLUB',
          cx,
          540,
          '500 22px ui-monospace, SFMono-Regular, monospace',
          'rgba(228, 232, 240, 0.9)',
        );
      } else {
        drawVercelTriangle(aCtx, cx, 258, 56, 'rgba(244, 246, 250, 0.92)', uvAspectX);
        drawTextTrueAspect(
          'VRC',
          cx,
          490,
          'italic 700 132px system-ui, -apple-system, sans-serif',
          'rgba(244, 246, 250, 0.88)',
          4.6,
        );
        drawTextTrueAspect(
          'VERCEL RACING CLUB',
          cx,
          550,
          '500 22px ui-monospace, SFMono-Regular, monospace',
          'rgba(214, 220, 230, 0.76)',
        );
      }
      aCtx.restore();
    };
    drawRacingPanel(frontCx, true);
    drawRacingPanel(backCx, false);

    aCtx.save();
    aCtx.fillStyle = 'rgba(238, 242, 248, 0.88)';
    aCtx.textAlign = 'center';
    aCtx.font = '600 19px ui-monospace, SFMono-Regular, monospace';
    aCtx.fillText('NEXT.JS', sleeveFrontCx, 360);
    aCtx.font = '500 15px ui-monospace, SFMono-Regular, monospace';
    aCtx.fillText('FLUID COMPUTE', sleeveFrontCx, 412);
    aCtx.fillText('AI SDK', sleeveFrontCx, 456);
    aCtx.restore();
  } else if (product.theme === 'chore-white' || product.theme === 'chore-black') {
    const stitchColor = isWhite ? 'rgba(164, 162, 156, 0.65)' : 'rgba(60, 64, 72, 0.85)';
    const trimColor = isWhite ? '#141518' : '#292c32';
    const markColor = isWhite ? '#121316' : '#f1f3f7';

    if (isWhite) {
      const cuffY = Math.round(LOGICAL_H * 0.83);
      aCtx.fillStyle = '#141519';
      aCtx.fillRect(TORSO_W_LOGICAL * 2, cuffY, LOGICAL_W - TORSO_W_LOGICAL * 2, LOGICAL_H - cuffY);
      aCtx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
      aCtx.lineWidth = 1.6;
      for (let sx = TORSO_W_LOGICAL * 2 + 12; sx < LOGICAL_W; sx += 22) {
        aCtx.beginPath();
        aCtx.moveTo(sx, cuffY + 4);
        aCtx.lineTo(sx, LOGICAL_H);
        aCtx.stroke();
      }
    }

    aCtx.save();
    aCtx.strokeStyle = stitchColor;
    aCtx.lineWidth = 2.6;
    aCtx.setLineDash([8, 6]);
    aCtx.strokeRect(frontCx - 30, 88, 60, 892);
    aCtx.strokeRect(frontCx + 76, 326, 200, 174);
    for (const px of [frontCx - 282, frontCx + 76]) {
      aCtx.strokeRect(px, 616, 206, 224);
    }
    aCtx.beginPath();
    aCtx.moveTo(backCx - 360, 236);
    aCtx.lineTo(backCx + 360, 236);
    aCtx.stroke();
    aCtx.setLineDash([]);

    for (let i = 0; i < 5; i++) {
      const by = 228 + i * 150;
      aCtx.beginPath();
      aCtx.ellipse(frontCx, by, 11 * uvAspectX, 11, 0, 0, Math.PI * 2);
      aCtx.fillStyle = isWhite ? '#d9d7d1' : '#1b1d22';
      aCtx.fill();
      aCtx.strokeStyle = trimColor;
      aCtx.lineWidth = 2.4;
      aCtx.stroke();
    }

    drawVercelTriangle(aCtx, frontCx + 224, 374, 32, markColor, uvAspectX);
    drawVercelTriangle(aCtx, backCx, 182, 30, markColor, uvAspectX);
    aCtx.restore();
  } else if (product.theme === 'tee-burst') {
    aCtx.save();
    drawTextTrueAspect(
      'VERSATILE',
      frontCx,
      338,
      '500 20px ui-monospace, SFMono-Regular, monospace',
      'rgba(238, 240, 246, 0.92)',
    );
    drawTextTrueAspect(
      'ACCELERATION',
      frontCx,
      366,
      '500 20px ui-monospace, SFMono-Regular, monospace',
      'rgba(238, 240, 246, 0.92)',
    );

    const drawBurst = (cx: number, cy: number, radius: number, alpha: number) => {
      aCtx.save();
      aCtx.translate(cx, cy);
      aCtx.scale(uvAspectX, 1);
      aCtx.strokeStyle = `rgba(244, 246, 250, ${alpha})`;
      aCtx.lineWidth = 2.8;
      const rays = 36;
      for (let i = 0; i < rays; i++) {
        const ang = (i / rays) * Math.PI * 2;
        const inner = radius * (0.30 + (i % 3) * 0.08);
        const outer = radius * (0.72 + ((i * 7) % 5) * 0.09);
        aCtx.beginPath();
        aCtx.moveTo(Math.cos(ang) * inner, Math.sin(ang) * inner);
        aCtx.lineTo(Math.cos(ang) * outer, Math.sin(ang) * outer);
        aCtx.stroke();
      }
      aCtx.restore();

      drawVercelTriangle(
        aCtx,
        cx,
        cy,
        radius * 0.78,
        `rgba(248, 250, 252, ${Math.min(1, alpha + 0.08)})`,
        uvAspectX,
        true,
        4.4,
      );
    };

    drawBurst(frontCx, 552, 148, 0.80);
    drawBurst(backCx, 444, 210, 0.90);
    aCtx.restore();
  } else if (product.theme === 'tee-fluid') {
    aCtx.save();
    drawTextTrueAspect(
      'VERSATILE',
      frontCx,
      336,
      '500 20px ui-monospace, SFMono-Regular, monospace',
      'rgba(238, 240, 246, 0.92)',
    );
    drawTextTrueAspect(
      'ACCELERATION',
      frontCx,
      364,
      '500 20px ui-monospace, SFMono-Regular, monospace',
      'rgba(238, 240, 246, 0.92)',
    );

    const drawFluid = (cx: number, cy: number, size: number, alpha: number) => {
      const strokes = [
        { dx: 0, dy: 0, w: 6.8, a: alpha },
        { dx: 5, dy: -4, w: 2.8, a: alpha * 0.55 },
        { dx: -4.5, dy: 4.5, w: 2.4, a: alpha * 0.45 },
      ];
      for (const s of strokes) {
        drawVercelTriangle(
          aCtx,
          cx + s.dx * uvAspectX,
          cy + s.dy,
          size,
          `rgba(248, 250, 252, ${s.a})`,
          uvAspectX,
          true,
          s.w,
        );
      }
    };

    drawFluid(frontCx, 558, 186, 0.90);
    drawFluid(backCx, 450, 236, 0.94);
    aCtx.restore();
  } else if (product.theme === 'lil-pix-sweater') {
    aCtx.save();
    const px = sleeveFrontCx - 24;
    const py = Math.round(LOGICAL_H * 0.84);
    aCtx.fillStyle = '#0b0c0f';
    aCtx.fillRect(px, py, 48, 44);
    aCtx.strokeStyle = 'rgba(238, 240, 246, 0.86)';
    aCtx.lineWidth = 3.0;
    aCtx.strokeRect(px + 6, py + 6, 36, 32);
    aCtx.fillStyle = 'rgba(244, 246, 250, 0.94)';
    aCtx.fillRect(px + 16, py + 15, 5, 13);
    aCtx.fillRect(px + 27, py + 15, 5, 13);
    aCtx.restore();
  }

  aCtx.restore();

  const map = new THREE.CanvasTexture(albedoCanvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = iosLite ? 1 : 4;
  map.needsUpdate = true;

  return {
    map,
    normalMap: primarySwatch.normalTex,
    roughnessMap: primarySwatch.roughTex,
  };
}
