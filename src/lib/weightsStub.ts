import { parseNedoWeights, type ParsedNedoWeights } from 'nedo-web-sim';

let cachedPromise: Promise<ParsedNedoWeights> | null = null;

export const DEFAULT_WEIGHTS_FP16_URL = './nedo-cloth-f16.nedw';
export const DEFAULT_WEIGHTS_FP32_URL = './nedo-cloth-f16.nedw';

export function loadDefaultWeights(): Promise<ParsedNedoWeights> {
  if (!cachedPromise) {
    cachedPromise = fetch('./nedo-cloth-f16.nedw')
      .then((res) => {
        if (!res.ok) throw new Error(`Failed to fetch cloth weights: HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((buf) => parseNedoWeights(buf));
  }
  return cachedPromise;
}

export function loadRigidWeights(): Promise<never> {
  return Promise.reject(new Error('Rigid weights are not bundled in this storefront build.'));
}

export function loadLocalDeformableWeights(): Promise<never> {
  return Promise.reject(new Error('Local deformable weights are not bundled in this storefront build.'));
}
