import type { ClothMaterial } from 'nedo-web-sim';

export type GarmentPatternKind = 'jacket' | 'chore' | 'tee' | 'sweater';

export interface StoreProduct {
  readonly id: string;
  readonly name: string;
  readonly price: string;
  readonly compareAt?: string;
  readonly pattern: GarmentPatternKind;
  readonly theme:
    | 'vrc-quilted'
    | 'chore-white'
    | 'chore-black'
    | 'tee-burst'
    | 'lil-pix-sweater'
    | 'tee-fluid';
  readonly widthMeters: number;
  readonly heightMeters: number;
  readonly material: ClothMaterial;
  readonly visual: {
    readonly sheen: number;
    readonly sheenRoughness: number;
    readonly sheenColor: number;
    readonly clearcoat?: number;
    readonly clearcoatRoughness?: number;
    readonly normalStrength: number;
  };
  readonly hoverResponse: number;
}

export const STORE_PRODUCTS: readonly StoreProduct[] = [
  {
    id: 'vrc-quilted-jacket',
    name: 'VRC Quilted Racing Jacket',
    price: '$325.00',
    pattern: 'jacket',
    theme: 'vrc-quilted',
    widthMeters: 0.78,
    heightMeters: 0.70,
    material: {
      density: 0.34,
      triKe: 24,
      triKa: 48,
      edgeKe: 0.0017,
      friction: 0.55,
      clothFriction: 0.45,
      dampingRate: 0.54,
      strainDamping: 0.0024,
    },
    visual: {
      sheen: 0.12,
      sheenRoughness: 0.48,
      sheenColor: 0x5c6472,
      clearcoat: 0.14,
      clearcoatRoughness: 0.52,
      normalStrength: 1.05,
    },
    hoverResponse: 1.0,
  },
  {
    id: 'white-chore-coat',
    name: 'White Canvas Chore Coat',
    price: '$200.00',
    compareAt: '$265.00',
    pattern: 'chore',
    theme: 'chore-white',
    widthMeters: 0.80,
    heightMeters: 0.74,
    material: {
      density: 0.42,
      triKe: 28,
      triKa: 56,
      edgeKe: 0.0019,
      friction: 0.65,
      clothFriction: 0.6,
      dampingRate: 0.44,
      strainDamping: 0.0024,
    },
    visual: {
      sheen: 0.14,
      sheenRoughness: 0.78,
      sheenColor: 0xffffff,
      normalStrength: 0.6,
    },
    hoverResponse: 0.95,
  },
  {
    id: 'black-chore-coat',
    name: 'Black Canvas Chore Coat',
    price: '$200.00',
    compareAt: '$265.00',
    pattern: 'chore',
    theme: 'chore-black',
    widthMeters: 0.80,
    heightMeters: 0.74,
    material: {
      density: 0.42,
      triKe: 28,
      triKa: 56,
      edgeKe: 0.0019,
      friction: 0.65,
      clothFriction: 0.6,
      dampingRate: 0.44,
      strainDamping: 0.0024,
    },
    visual: {
      sheen: 0.16,
      sheenRoughness: 0.74,
      sheenColor: 0x555c68,
      normalStrength: 0.65,
    },
    hoverResponse: 0.95,
  },
  {
    id: 'origin-tee-burst',
    name: 'Origin Tee - Burst',
    price: '$40.00',
    pattern: 'tee',
    theme: 'tee-burst',
    widthMeters: 0.76,
    heightMeters: 0.72,
    material: {
      density: 0.21,
      triKe: 12,
      triKa: 24,
      edgeKe: 0.00028,
      friction: 0.58,
      clothFriction: 0.52,
      dampingRate: 0.44,
      strainDamping: 0.0016,
    },
    visual: {
      sheen: 0.18,
      sheenRoughness: 0.76,
      sheenColor: 0x4f5662,
      normalStrength: 0.42,
    },
    hoverResponse: 1.25,
  },
  {
    id: 'lil-pix-sweater',
    name: 'Lil Pix Luxe Sweater',
    price: '$135.00',
    pattern: 'sweater',
    theme: 'lil-pix-sweater',
    widthMeters: 0.80,
    heightMeters: 0.72,
    material: {
      density: 0.38,
      triKe: 16,
      triKa: 32,
      edgeKe: 0.0011,
      friction: 0.72,
      clothFriction: 0.65,
      dampingRate: 0.54,
      strainDamping: 0.0022,
    },
    visual: {
      sheen: 0.20,
      sheenRoughness: 0.82,
      sheenColor: 0x606673,
      normalStrength: 1.0,
    },
    hoverResponse: 1.05,
  },
  {
    id: 'origin-tee-fluid',
    name: 'Origin Tee - Fluid',
    price: '$40.00',
    pattern: 'tee',
    theme: 'tee-fluid',
    widthMeters: 0.76,
    heightMeters: 0.72,
    material: {
      density: 0.21,
      triKe: 12,
      triKa: 24,
      edgeKe: 0.00028,
      friction: 0.58,
      clothFriction: 0.52,
      dampingRate: 0.44,
      strainDamping: 0.0016,
    },
    visual: {
      sheen: 0.18,
      sheenRoughness: 0.76,
      sheenColor: 0x4f5662,
      normalStrength: 0.42,
    },
    hoverResponse: 1.25,
  },
];
