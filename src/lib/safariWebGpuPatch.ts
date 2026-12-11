/**
 * Runtime WGSL workaround for an Apple WebKit (Safari 26/27) WGSL-to-Metal compiler bug:
 * WebKit's generated `__wgslAtomicCompareExchangeWeak` helper uses `decltype(compare)` as a
 * struct template argument, which in MSL resolves to `thread unsigned int` and fails Metal
 * compilation with `error: field may not be qualified with an address space`.
 *
 * When running on Apple WebKit, this module intercepts `device.createShaderModule` and
 * transparently converts nedo-web-sim's cloth CAS float-accumulation loops (`gradBuf`,
 * `groupStats.sumSq`, `poolBuckets`, and face-normal accumulation) into lock-free fixed-point
 * integer `atomicAdd` (with `array<vec4<i32>>` on `gradBuf` so Apple Metal FTZ can never flush
 * small integer values). Non-WebKit browsers are completely untouched.
 */

const GRAD_SCALE = '2048.0';
const INV_GRAD_SCALE = '(1.0 / 2048.0)';
const GRAD_TERM_CLAMP = '1.0e8';
const SUMSQ_SCALE = '65536.0';
const INV_SUMSQ_SCALE = '(1.0 / 65536.0)';
const POOL_SCALE = '65536.0';
const INV_POOL_SCALE = '(1.0 / 65536.0)';
const NORM_SCALE = '1.0e8';

export function isIosDevice(): boolean {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent;
  return (
    /iPhone|iPad|iPod/i.test(ua) ||
    (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1)
  );
}

export function isAppleWebKit(): boolean {
  if (typeof navigator === 'undefined') return false;
  if (isIosDevice()) return true;
  const ua = navigator.userAgent;
  return /AppleWebKit/i.test(ua) && !/Chrome|Chromium|Edg|OPR|Firefox/i.test(ua);
}

function patchClothWgslForWebKit(code: string): string {
  let out = code;

  // 1a. vertex_base_grad (writer): type gradBuf as array<vec4<i32>> (immune to Metal float FTZ)
  if (out.includes('fn vertex_base_grad(') && out.includes('gradBuf[i] = vec4<f32>(total, 0.0);')) {
    out = out
      .replace(
        'var<storage, read_write> gradBuf: array<vec4<f32>>;',
        'var<storage, read_write> gradBuf: array<vec4<i32>>;',
      )
      .replace(
        'gradBuf[i] = vec4<f32>(total, 0.0);',
        `gradBuf[i] = vec4<i32>(
    i32(clamp(total.x * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    i32(clamp(total.y * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    i32(clamp(total.z * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    0
  );`,
      );
  }

  // 1b. gather_corner_grad / gather_corner_grad_pair (writers): accumulate fixed-point i32 into outGrad
  if (out.includes('fn gather_corner_grad(') && out.includes('outGrad[v] = vec4<f32>(outGrad[v].xyz + sum, 0.0);')) {
    out = out
      .replace(
        'var<storage, read_write> outGrad: array<vec4<f32>>;',
        'var<storage, read_write> outGrad: array<vec4<i32>>;',
      )
      .replaceAll(
        'outGrad[v] = vec4<f32>(outGrad[v].xyz + sum, 0.0);',
        `outGrad[v] = outGrad[v] + vec4<i32>(
    i32(clamp(sum.x * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    i32(clamp(sum.y * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    i32(clamp(sum.z * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP})),
    0
  );`,
      );
  }

  // 1c. eval_constraints / cloth_vt_gradient / cloth_ee_gradient / analytic_surface_grad (atomic writers on gradU32)
  if (out.includes('gradU32: array<atomic<u32>>') && out.includes('atomicCompareExchangeWeak(&gradU32[')) {
    out = out.replace(
      /fn atomic_add_f32\(slot: u32, delta: f32\)\s*\{[\s\S]*?atomicCompareExchangeWeak\(&gradU32\[slot\][\s\S]*?\}\s*\}/,
      `fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  let _q = i32(clamp(delta * ${GRAD_SCALE}, -${GRAD_TERM_CLAMP}, ${GRAD_TERM_CLAMP}));
  if (_q != 0) { atomicAdd(&gradU32[slot], bitcast<u32>(_q)); }
}`,
    );
  }

  // 1d + 2. nn_reduce_peak / nn_reduce_sq / nn_reduce_finalize / nn_reduce_per_group:
  // read gradBuf as array<vec4<i32>> AND replace CAS sumSq with unsigned fixed-point atomicAdd
  if (out.includes('fn nn_reduce_peak(') && out.includes('groupStats: array<atomic<u32>>')) {
    out = out
      .replace(
        'var<storage, read> gradBuf: array<vec4<f32>>;',
        'var<storage, read> gradBuf: array<vec4<i32>>;',
      )
      .replaceAll(
        'let gr = gradBuf[i].xyz;',
        `let gr = vec3<f32>(gradBuf[i].xyz) * ${INV_GRAD_SCALE};`,
      )
      .replace(
        /fn atomic_add_f32\(idx: u32, delta: f32\)\s*\{[\s\S]*?atomicCompareExchangeWeak\(&groupStats\[idx\][\s\S]*?\}\s*\}/,
        `fn atomic_add_f32(idx: u32, delta: f32) {
  if (delta <= 0.0) { return; }
  let _q = u32(clamp(delta * ${SUMSQ_SCALE}, 0.0, 4.0e9));
  if (_q != 0u) { atomicAdd(&groupStats[idx], _q); }
}`,
      )
      .replace(
        'let sumSq = bitcast<f32>(atomicLoad(&groupStats[g * 4u + 1u]));',
        `let sumSq = f32(atomicLoad(&groupStats[g * 4u + 1u])) * ${INV_SUMSQ_SCALE};`,
      );
  }

  // 3a. nn_update (FP32 & FP16 writers on poolBuckets): signed fixed-point atomicAdd
  if (out.includes('poolBuckets: array<atomic<u32>>') && out.includes('atomicCompareExchangeWeak(&poolBuckets[')) {
    out = out.replace(
      /fn atomic_add_pool\(idx: u32, delta: f32\)\s*\{[\s\S]*?atomicCompareExchangeWeak\(&poolBuckets\[idx\][\s\S]*?\}\s*\}/,
      `fn atomic_add_pool(idx: u32, delta: f32) {
  if (delta == 0.0) { return; }
  let _q = i32(clamp(delta * ${POOL_SCALE}, -2.0e9, 2.0e9));
  if (_q != 0) { atomicAdd(&poolBuckets[idx], bitcast<u32>(_q)); }
}`,
    );
  }

  // 3b. nn_scale_head (reader of poolBuckets): decode signed fixed-point i32
  if (out.includes('fn nn_scale_head(') && out.includes('sum = sum + bitcast<f32>(poolBuckets[idx]);')) {
    out = out.replace(
      'sum = sum + bitcast<f32>(poolBuckets[idx]);',
      `sum = sum + f32(bitcast<i32>(poolBuckets[idx])) * ${INV_POOL_SCALE};`,
    );
  }

  // 4a. export_accum_face_normals / export_normalize_normals (packedNormU32)
  if (out.includes('packedNormU32: array<atomic<u32>>') && out.includes('atomicCompareExchangeWeak(&packedNormU32[')) {
    out = out.replace(
      /fn atomic_add_norm_f32\(slot: u32, delta: f32\)\s*\{[\s\S]*?atomicCompareExchangeWeak\(&packedNormU32\[slot\][\s\S]*?\}\s*\}/,
      `fn atomic_add_norm_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  let _q = i32(clamp(delta * ${NORM_SCALE}, -2.0e9, 2.0e9));
  if (_q != 0) { atomicAdd(&packedNormU32[slot], bitcast<u32>(_q)); }
}`,
    );
    out = out
      .replace('bitcast<f32>(atomicLoad(&packedNormU32[base]))', 'f32(bitcast<i32>(atomicLoad(&packedNormU32[base])))')
      .replace('bitcast<f32>(atomicLoad(&packedNormU32[base + 1u]))', 'f32(bitcast<i32>(atomicLoad(&packedNormU32[base + 1u])))')
      .replace('bitcast<f32>(atomicLoad(&packedNormU32[base + 2u]))', 'f32(bitcast<i32>(atomicLoad(&packedNormU32[base + 2u])))');
  }

  // 4b. skin_norm_accum / skin_norm_normalize (outNormU32)
  if (out.includes('outNormU32: array<atomic<u32>>') && out.includes('atomicCompareExchangeWeak(&outNormU32[')) {
    out = out.replace(
      /fn atomic_add_f32\(slot: u32, delta: f32\)\s*\{[\s\S]*?atomicCompareExchangeWeak\(&outNormU32\[slot\][\s\S]*?\}\s*\}/,
      `fn atomic_add_f32(slot: u32, delta: f32) {
  if (delta == 0.0) { return; }
  let _q = i32(clamp(delta * ${NORM_SCALE}, -2.0e9, 2.0e9));
  if (_q != 0) { atomicAdd(&outNormU32[slot], bitcast<u32>(_q)); }
}`,
    );
    out = out
      .replace('bitcast<f32>(atomicLoad(&outNormU32[base]))', 'f32(bitcast<i32>(atomicLoad(&outNormU32[base])))')
      .replace('bitcast<f32>(atomicLoad(&outNormU32[base + 1u]))', 'f32(bitcast<i32>(atomicLoad(&outNormU32[base + 1u])))')
      .replace('bitcast<f32>(atomicLoad(&outNormU32[base + 2u]))', 'f32(bitcast<i32>(atomicLoad(&outNormU32[base + 2u])))');
  }

  return out;
}

interface WebGpuShaderDevice {
  createShaderModule(descriptor: { code: string; [key: string]: unknown }): unknown;
}

const patchedDevices = new WeakSet<object>();

export function installSafariWebGpuPatch(device: unknown): void {
  if (!isAppleWebKit() || !device || typeof device !== 'object') return;
  if (patchedDevices.has(device)) return;
  patchedDevices.add(device);

  const gpu = device as WebGpuShaderDevice;
  const origCreateShaderModule = gpu.createShaderModule.bind(gpu);
  gpu.createShaderModule = (descriptor: { code: string; [key: string]: unknown }): unknown => {
    if (typeof descriptor?.code === 'string') {
      const patched = patchClothWgslForWebKit(descriptor.code);
      if (patched !== descriptor.code) {
        return origCreateShaderModule({ ...descriptor, code: patched });
      }
    }
    return origCreateShaderModule(descriptor);
  };
}
