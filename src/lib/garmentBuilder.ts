import { validateClothMesh, weldSurfaceMesh } from 'nedo-web-sim';
import type { GarmentPatternKind } from './products';

export interface SewnGarmentMesh {
  readonly simPositions: Float32Array;
  readonly simTriangles: Uint32Array;
  readonly renderPositions: Float32Array;
  readonly renderTriangles: Uint32Array;
  readonly renderUvs: Float32Array;
  readonly renderToSim: Uint32Array;
  readonly pinnedVertices: Uint32Array;
  /** Wire centerline in garment-local coordinates, from left shoulder to right. */
  readonly hangerBar: readonly [number, number, number][];
  readonly simVertexCount: number;
  readonly simTriangleCount: number;
}

interface PatternSpec {
  tw: number; // torso columns (even)
  th: number; // torso rows
  neckCols: number;
  armBotRow: number;
  sl: number; // sleeve length segments
  collarRows: number; // structured 3D collar height rows (0 = crew, 2 = jacket/chore collar)
  collarHeight: number;
  collarFlare: number; // outward fold flare on chore collar
  torsoHalfWTop: number;
  torsoHalfWBot: number;
  shoulderDrop: number;
  neckDropFront: number;
  neckDropBack: number;
  sleeveLenX: number;
  sleeveDropY: number;
  cuffScale: number;
  seamHalfZ: number;
  chestExtraZ: number;
}

function getPatternSpec(kind: GarmentPatternKind, compact = false): PatternSpec {
  const tw = compact ? 12 : 16;
  const th = compact ? 14 : 18;
  const neckCols = compact ? 3 : 4;
  const armBotRow = compact ? 9 : 12;
  const longSl = compact ? 7 : 9;
  const shortSl = compact ? 4 : 5;

  if (kind === 'tee') {
    return {
      tw,
      th,
      neckCols,
      armBotRow,
      sl: shortSl,
      collarRows: 1,
      collarHeight: 0.008,
      collarFlare: 0.0,
      torsoHalfWTop: 0.256,
      torsoHalfWBot: 0.268,
      shoulderDrop: 0.044,
      neckDropFront: 0.070,
      neckDropBack: 0.022,
      sleeveLenX: 0.215,
      sleeveDropY: 0.165,
      cuffScale: 0.85,
      seamHalfZ: 0.007,
      chestExtraZ: 0.017,
    };
  }
  if (kind === 'jacket') {
    return {
      tw,
      th,
      neckCols,
      armBotRow,
      sl: longSl,
      collarRows: 2,
      collarHeight: 0.042, // crisp stand-up motorsport collar
      collarFlare: 0.002,
      torsoHalfWTop: 0.256,
      torsoHalfWBot: 0.240,
      shoulderDrop: 0.046,
      neckDropFront: 0.026,
      neckDropBack: 0.010,
      sleeveLenX: 0.242,
      sleeveDropY: 0.455,
      cuffScale: 0.56,
      seamHalfZ: 0.008,
      chestExtraZ: 0.024,
    };
  }
  if (kind === 'chore') {
    return {
      tw,
      th,
      neckCols,
      armBotRow,
      sl: longSl,
      collarRows: 2,
      collarHeight: 0.032, // refined tailored workwear collar
      collarFlare: 0.006,
      torsoHalfWTop: 0.252,
      torsoHalfWBot: 0.268,
      shoulderDrop: 0.042,
      neckDropFront: 0.046,
      neckDropBack: 0.015,
      sleeveLenX: 0.236,
      sleeveDropY: 0.475,
      cuffScale: 0.68,
      seamHalfZ: 0.008,
      chestExtraZ: 0.023,
    };
  }
  // 'sweater'
  return {
    tw,
    th,
    neckCols,
    armBotRow,
    sl: longSl,
    collarRows: 1,
    collarHeight: 0.012, // subtle ribbed crew collar
    collarFlare: 0.0,
    torsoHalfWTop: 0.258,
    torsoHalfWBot: 0.246,
    shoulderDrop: 0.046,
    neckDropFront: 0.060,
    neckDropBack: 0.020,
    sleeveLenX: 0.238,
    sleeveDropY: 0.465,
    cuffScale: 0.58,
    seamHalfZ: 0.0072,
    chestExtraZ: 0.022,
  };
}

/**
 * Builds a high-resolution, boundary-conforming, strictly manifold 3D hollow sewn garment:
 * - Curved torso + seamlessly welded angled sleeve tubes + structured 3D collar ring
 * - 3-zone UV atlas:
 *     [0.00 .. 0.40] Front Torso & Collar
 *     [0.40 .. 0.80] Back Torso & Collar
 *     [0.80 .. 1.00] Sleeve-local strip (v=0 wrist cuff -> v=1 shoulder armhole)
 *   so turned cuffs, ribbed wrists, and sleeve graphics wrap cleanly with zero distortion!
 * - `weldSurfaceMesh()` merges coincident armhole/collar UV-seam vertices cleanly while
 *   keeping front & back joined by a 14 mm gusset strip for guaranteed manifoldness.
 */
export function buildSewnGarmentMesh(options: {
  kind: GarmentPatternKind;
  widthMeters: number;
  heightMeters: number;
  center: readonly [number, number, number];
  label: string;
  compact?: boolean;
}): SewnGarmentMesh {
  const { kind, widthMeters, heightMeters, center, label, compact = false } = options;
  const spec = getPatternSpec(kind, compact);
  const { tw, th, neckCols, armBotRow, sl, collarRows } = spec;
  const sh = th - armBotRow;
  const midCol = tw / 2;
  const neckL = midCol - neckCols;
  const neckR = midCol + neckCols;
  const [cxW, cyW, czW] = center;

  const posList: number[] = [];
  const uvList: number[] = [];
  const triList: number[] = [];

  const pushVertUV = (
    nx: number,
    ny: number,
    zOff: number,
    texU: number,
    texV: number,
  ): number => {
    const px = cxW + nx * widthMeters;
    const py = cyW + (ny - 0.5) * heightMeters;
    const pz = czW + zOff;
    const idx = posList.length / 3;
    posList.push(px, py, pz);
    uvList.push(texU, texV);
    return idx;
  };

  // Map torso coordinates (nx in [-0.28..0.28], ny in [0..1]) cleanly into [0..0.40] or [0.40..0.80]
  const torsoUV = (nx: number, ny: number, isFront: boolean): [number, number] => {
    const uLocal = Math.max(0.02, Math.min(0.98, (nx / 0.58) + 0.5));
    const vLocal = Math.max(0.01, Math.min(0.99, ny));
    const u = isFront ? 0.005 + uLocal * 0.39 : 0.405 + (1 - uLocal) * 0.39;
    return [u, vLocal];
  };

  // Compute smooth torso point (nx, ny, zOff) for (i in 0..tw, j in 0..th)
  const torsoCoords = (i: number, j: number, isFront: boolean): [number, number, number] => {
    const u = i / tw;
    const v = j / th;
    const s = (u - 0.5) * 2;
    const absS = Math.abs(s);

    const swell = Math.sin(v * Math.PI) * 0.008;
    const halfW = spec.torsoHalfWBot + (spec.torsoHalfWTop - spec.torsoHalfWBot) * v + swell;
    const nx = s * halfW;

    let topY = 0.945;
    const neckSpan = neckCols / midCol;
    if (absS < neckSpan) {
      const t = absS / neckSpan;
      const scoop = (1 - t * t) * (isFront ? spec.neckDropFront : spec.neckDropBack);
      topY = 0.945 - scoop;
    } else {
      const t = (absS - neckSpan) / Math.max(1e-4, 1 - neckSpan);
      topY = 0.945 - t * spec.shoulderDrop;
    }

    const botY = 0.03;
    const ny = botY + v * (topY - botY);

    const sideProfile = Math.sin(u * Math.PI);
    const topPinch =
      absS >= neckSpan ? Math.sin(Math.min(1, (1 - v) * 3.5) * Math.PI * 0.5) : 1.0;
    const wave = Math.sin(u * Math.PI * 4.0) * 0.0018 * sideProfile;
    const halfZ = spec.seamHalfZ + spec.chestExtraZ * sideProfile * topPinch + wave;

    return [nx, ny, isFront ? halfZ : -halfZ];
  };

  // 1. Allocate Torso Front & Back grids
  const torsoF: number[][] = Array.from({ length: tw + 1 }, () => new Array(th + 1));
  const torsoB: number[][] = Array.from({ length: tw + 1 }, () => new Array(th + 1));

  for (let i = 0; i <= tw; i++) {
    for (let j = 0; j <= th; j++) {
      const [fx, fy, fz] = torsoCoords(i, j, true);
      const [bx, by, bz] = torsoCoords(i, j, false);
      const [fu, fv] = torsoUV(fx, fy, true);
      const [bu, bv] = torsoUV(bx, by, false);
      torsoF[i][j] = pushVertUV(fx, fy, fz, fu, fv);
      torsoB[i][j] = pushVertUV(bx, by, bz, bu, bv);
    }
  }

  // 2. Allocate Left & Right Sleeve Front & Back tubes with dedicated sleeve-local UVs!
  // s = 0 vertices sit at EXACT torso armhole positions so `weldSurfaceMesh` joins them seamlessly.
  const buildSleeve = (side: -1 | 1) => {
    const sleeveF: number[][] = Array.from({ length: sl + 1 }, () => new Array(sh + 1));
    const sleeveB: number[][] = Array.from({ length: sl + 1 }, () => new Array(sh + 1));
    const torsoCol = side === -1 ? 0 : tw;

    const armTop = torsoCoords(torsoCol, th, true);
    const armBot = torsoCoords(torsoCol, armBotRow, true);
    const armMidX = (armTop[0] + armBot[0]) * 0.5;
    const armMidY = (armTop[1] + armBot[1]) * 0.5;
    const armHalfH = Math.abs(armTop[1] - armBot[1]) * 0.5;

    const dirX = side * spec.sleeveLenX;
    const dirY = -spec.sleeveDropY;
    const dirLen = Math.hypot(dirX, dirY);
    const perpX = -side * (dirY / dirLen);
    const perpY = side * (dirX / dirLen);

    // Sleeve UV strip lives in [0.805 .. 0.995]; left half = front of sleeve, right half = back
    const sleeveUV = (s: number, k: number, isFront: boolean): [number, number] => {
      const tLen = s / sl; // 0 = shoulder, 1 = cuff
      const vLocal = 1 - tLen; // 1 = top (armhole), 0 = bottom (wrist cuff)
      const uCirc = k / sh; // 0 = underside, 1 = topside
      // Encode side (-1 left, +1 right) cleanly so wrist patch only appears on viewer-right (wearer's left) sleeve!
      const uBase = isFront ? 0.808 : 0.904;
      const uVal = uBase + (side === 1 ? uCirc : 1 - uCirc) * 0.088;
      return [uVal, 0.02 + vLocal * 0.96];
    };

    // s = 0 copies exact torso armhole positions with sleeve UVs (welded into 1 sim vertex!)
    for (let k = 0; k <= sh; k++) {
      const [fx, fy, fz] = torsoCoords(torsoCol, armBotRow + k, true);
      const [bx, by, bz] = torsoCoords(torsoCol, armBotRow + k, false);
      const [fu, fv] = sleeveUV(0, k, true);
      const [bu, bv] = sleeveUV(0, k, false);
      sleeveF[0][k] = pushVertUV(fx, fy, fz, fu, fv);
      sleeveB[0][k] = pushVertUV(bx, by, bz, bu, bv);
    }

    for (let s = 1; s <= sl; s++) {
      const t = s / sl;
      const curveDroop = t * t * 0.032;
      const cx = armMidX + dirX * t;
      const cy = armMidY + dirY * t - curveDroop;

      // Ease out of the armhole so the first sleeve ring doesn't fold back
      // across the torso or leave triangles thinner than the contact barrier.
      const orientBlend = t * t * (3 - 2 * t);
      const nxAxis = perpX * orientBlend;
      const nyAxis = 1.0 * (1 - orientBlend) + perpY * orientBlend;
      const axisLen = Math.hypot(nxAxis, nyAxis);
      const ux = nxAxis / axisLen;
      const uy = nyAxis / axisLen;

      const halfH = armHalfH * (1 - (1 - spec.cuffScale) * t);

      for (let k = 0; k <= sh; k++) {
        const kv = (k / sh) * 2 - 1;
        const px = cx + ux * kv * halfH;
        const py = cy + uy * kv * halfH;

        const tubeProfile = Math.sin((k / sh) * Math.PI);
        const halfZ = spec.seamHalfZ + spec.chestExtraZ * 0.68 * tubeProfile * (1 - 0.25 * t);

        const [fu, fv] = sleeveUV(s, k, true);
        const [bu, bv] = sleeveUV(s, k, false);
        sleeveF[s][k] = pushVertUV(px, py, halfZ, fu, fv);
        sleeveB[s][k] = pushVertUV(px, py, -halfZ, bu, bv);
      }
    }

    return { sleeveF, sleeveB };
  };

  const leftSleeve = buildSleeve(-1);
  const rightSleeve = buildSleeve(1);

  const pushQuad = (bl: number, br: number, tr: number, tl: number, flip: boolean) => {
    if (!flip) {
      triList.push(bl, br, tr, bl, tr, tl);
    } else {
      triList.push(bl, br, tl, br, tr, tl);
    }
  };

  // 3. Emit Torso Front (+Z) and Back (-Z) triangles
  for (let i = 0; i < tw; i++) {
    for (let j = 0; j < th; j++) {
      const alt = ((i + j) & 1) === 1;
      pushQuad(torsoF[i][j], torsoF[i + 1][j], torsoF[i + 1][j + 1], torsoF[i][j + 1], alt);
      pushQuad(torsoB[i + 1][j], torsoB[i][j], torsoB[i][j + 1], torsoB[i + 1][j + 1], alt);
    }
  }

  // 4. Emit Left & Right Sleeve triangles
  for (let s = 0; s < sl; s++) {
    for (let k = 0; k < sh; k++) {
      const alt = ((s + k) & 1) === 1;
      pushQuad(
        leftSleeve.sleeveF[s + 1][k],
        leftSleeve.sleeveF[s][k],
        leftSleeve.sleeveF[s][k + 1],
        leftSleeve.sleeveF[s + 1][k + 1],
        alt,
      );
      pushQuad(
        leftSleeve.sleeveB[s][k],
        leftSleeve.sleeveB[s + 1][k],
        leftSleeve.sleeveB[s + 1][k + 1],
        leftSleeve.sleeveB[s][k + 1],
        alt,
      );
      pushQuad(
        rightSleeve.sleeveF[s][k],
        rightSleeve.sleeveF[s + 1][k],
        rightSleeve.sleeveF[s + 1][k + 1],
        rightSleeve.sleeveF[s][k + 1],
        alt,
      );
      pushQuad(
        rightSleeve.sleeveB[s + 1][k],
        rightSleeve.sleeveB[s][k],
        rightSleeve.sleeveB[s][k + 1],
        rightSleeve.sleeveB[s + 1][k + 1],
        alt,
      );
    }
  }

  // 5. Structured 3D Collar Ring extending cleanly upward from the neck opening (neckL..neckR)
  // Joined cleanly at neckL and neckR via collar side-seam gussets!
  const collarW = neckR - neckL;
  const collarF: number[][] = Array.from({ length: collarW + 1 }, () =>
    new Array(collarRows + 1),
  );
  const collarB: number[][] = Array.from({ length: collarW + 1 }, () =>
    new Array(collarRows + 1),
  );

  for (let c = 0; c <= collarW; c++) {
    const ti = neckL + c;
    collarF[c][0] = torsoF[ti][th];
    collarB[c][0] = torsoB[ti][th];

    const [fx0, fy0, fz0] = torsoCoords(ti, th, true);
    const [bx0, by0, bz0] = torsoCoords(ti, th, false);
    const sideDir = (c / collarW) * 2 - 1; // -1..1

    for (let r = 1; r <= collarRows; r++) {
      const rt = r / collarRows;
      // Chore coat flares gently outward like a tailored collar; jacket rises cleanly
      const outX = sideDir * spec.collarFlare * rt * rt;
      const outZ = spec.collarFlare * 0.45 * rt;
      const rise = spec.collarHeight * rt;

      // On chore coats, slightly open the front-center V of the collar
      const frontNotch = kind === 'chore' ? (1 - Math.abs(sideDir)) * 0.014 * rt : 0;

      const fx = fx0 + outX;
      const fy = fy0 + rise - frontNotch;
      const fz = fz0 + outZ;
      const bx = bx0 + outX;
      const by = by0 + rise;
      const bz = bz0 - outZ;

      const [fu, fv] = torsoUV(fx, Math.min(0.99, fy), true);
      const [bu, bv] = torsoUV(bx, Math.min(0.99, by), false);
      collarF[c][r] = pushVertUV(fx, fy, fz, fu, fv);
      collarB[c][r] = pushVertUV(bx, by, bz, bu, bv);
    }
  }

  for (let c = 0; c < collarW; c++) {
    for (let r = 0; r < collarRows; r++) {
      const alt = ((c + r) & 1) === 1;
      pushQuad(collarF[c][r], collarF[c + 1][r], collarF[c + 1][r + 1], collarF[c][r + 1], alt);
      pushQuad(collarB[c + 1][r], collarB[c][r], collarB[c][r + 1], collarB[c + 1][r + 1], alt);
    }
  }

  // 6. Tailored seam-gusset strips closing Front & Back along all SEAMS (shoulders, sleeves, sides, collar sides)
  const stitchEdge = (fa: number, fb: number, ba: number, bb: number) => {
    triList.push(fa, ba, bb, fa, bb, fb);
  };

  // Left & right collar side seams (closes collar ring into a true hollow neck tube!)
  for (let r = 0; r < collarRows; r++) {
    // Left collar side (top-to-bottom along c = 0 -> outward normal -X)
    stitchEdge(collarF[0][r + 1], collarF[0][r], collarB[0][r + 1], collarB[0][r]);
    // Right collar side (bottom-to-top along c = collarW -> outward normal +X)
    stitchEdge(
      collarF[collarW][r],
      collarF[collarW][r + 1],
      collarB[collarW][r],
      collarB[collarW][r + 1],
    );
  }

  // Torso side seams
  for (let j = armBotRow; j > 0; j--) {
    stitchEdge(torsoF[0][j], torsoF[0][j - 1], torsoB[0][j], torsoB[0][j - 1]);
  }
  for (let j = 0; j < armBotRow; j++) {
    stitchEdge(torsoF[tw][j], torsoF[tw][j + 1], torsoB[tw][j], torsoB[tw][j + 1]);
  }
  // Shoulder seams
  for (let i = neckL; i > 0; i--) {
    stitchEdge(torsoF[i][th], torsoF[i - 1][th], torsoB[i][th], torsoB[i - 1][th]);
  }
  for (let i = tw; i > neckR; i--) {
    stitchEdge(torsoF[i][th], torsoF[i - 1][th], torsoB[i][th], torsoB[i - 1][th]);
  }
  // Sleeve top & underside seams
  for (let s = 0; s < sl; s++) {
    stitchEdge(
      leftSleeve.sleeveF[s][sh],
      leftSleeve.sleeveF[s + 1][sh],
      leftSleeve.sleeveB[s][sh],
      leftSleeve.sleeveB[s + 1][sh],
    );
    stitchEdge(
      rightSleeve.sleeveF[s][0],
      rightSleeve.sleeveF[s + 1][0],
      rightSleeve.sleeveB[s][0],
      rightSleeve.sleeveB[s + 1][0],
    );
  }
  for (let s = sl; s > 0; s--) {
    stitchEdge(
      leftSleeve.sleeveF[s][0],
      leftSleeve.sleeveF[s - 1][0],
      leftSleeve.sleeveB[s][0],
      leftSleeve.sleeveB[s - 1][0],
    );
    stitchEdge(
      rightSleeve.sleeveF[s][sh],
      rightSleeve.sleeveF[s - 1][sh],
      rightSleeve.sleeveB[s][sh],
      rightSleeve.sleeveB[s - 1][sh],
    );
  }

  const renderPositions = new Float32Array(posList);
  const renderUvs = new Float32Array(uvList);
  const renderTriangles = new Uint32Array(triList);

  // Weld ONLY coincident armhole UV-seam vertices into a single continuous simulation mesh
  const welded = weldSurfaceMesh(renderPositions, renderTriangles, 1e-4);
  const report = validateClothMesh(welded.simPositions, welded.simTriangles);
  if (!report.valid) {
    throw new Error(
      `Invalid tailored 3D garment mesh for ${label}: ${report.issues
        .slice(0, 6)
        .map((i) => i.message)
        .join('; ')}`,
    );
  }

  // 7. Pin top shoulder seams (front & back) as a tailored hanger
  const pinnedSet = new Set<number>();
  for (let i = 0; i <= neckL; i++) {
    pinnedSet.add(welded.renderToSim[torsoF[i][th]]);
    pinnedSet.add(welded.renderToSim[torsoB[i][th]]);
  }
  for (let i = neckR; i <= tw; i++) {
    pinnedSet.add(welded.renderToSim[torsoF[i][th]]);
    pinnedSet.add(welded.renderToSim[torsoB[i][th]]);
  }

  // Tuck the arms under the shoulder seams and follow the back neckline,
  // rather than raising the whole hanger above the collar tips.
  const underSeam = (i: number): [number, number, number] => {
    const [x, y] = torsoCoords(i, th, true);
    return [x * widthMeters, (y - 0.5) * heightMeters - 0.009, 0];
  };
  const backNeck = collarB[neckCols][collarRows];
  const crownY = renderPositions[backNeck * 3 + 1] - cyW + 0.009;

  return {
    simPositions: welded.simPositions,
    simTriangles: welded.simTriangles,
    renderPositions,
    renderTriangles,
    renderUvs,
    renderToSim: welded.renderToSim,
    pinnedVertices: new Uint32Array(pinnedSet),
    hangerBar: [underSeam(0), underSeam(neckL), [0, crownY, 0], underSeam(neckR), underSeam(tw)],
    simVertexCount: welded.simVertexCount,
    simTriangleCount: welded.simTriangles.length / 3,
  };
}
