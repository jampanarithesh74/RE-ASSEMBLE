import * as THREE from 'three';
import type { BoxCollider, CylinderCollider } from './types';

export const PLAYABLE_BOUNDS = {
  minX: -52,
  maxX: 52,
  minZ: -124,
  maxZ: 38,
  abyssY: -5.5,
};

/**
 * Deterministic ground height function shared by terrain mesh, prop placement,
 * player ground collision, and camera anti-clipping.
 */
export function groundHeightAt(x: number, z: number): number {
  const onNorthBridge = Math.abs(x) < 4.55 && z <= -57.5 && z >= -90.5;
  const distChamber = Math.hypot(x, z + 104);
  const onOriginChamber = distChamber <= 15.2;

  if (onOriginChamber || onNorthBridge) {
    return 0.22;
  }

  // Check if outside the main industrial plateau shelf -> drops into the chasm
  const edgeX = Math.max(0, Math.abs(x) - 50);
  const edgeSouth = Math.max(0, z - 36);
  const edgeNorth = Math.max(0, -60 - z);

  const dropDist = Math.max(edgeX, edgeSouth, edgeNorth);
  if (dropDist > 0.001) {
    // Smooth cliff drop into the outer industrial canyon
    return -Math.min(18, dropDist * 2.1);
  }

  // Gentle organic terrain undulation
  let h =
    Math.sin(x * 0.065) * Math.cos(z * 0.055) * 0.32 +
    Math.sin(x * 0.14 + 1.2) * Math.sin(z * 0.12) * 0.14;

  // Flatten Awakening Pad area (0, 18)
  const distStart = Math.hypot(x - 0, z - 18);
  if (distStart < 9) {
    const t = THREE.MathUtils.smoothstep(distStart, 4.5, 9);
    h = THREE.MathUtils.lerp(0.0, h, t);
  }

  // Flatten Power Station pad (-24, -18)
  const distPower = Math.hypot(x + 24, z + 18);
  if (distPower < 13) {
    const t = THREE.MathUtils.smoothstep(distPower, 7.5, 13);
    h = THREE.MathUtils.lerp(0.15, h, t);
  }

  // Flatten Gate Plaza (0, -52)
  const distGate = Math.hypot(x - 0, z + 52);
  if (distGate < 14) {
    const t = THREE.MathUtils.smoothstep(distGate, 8, 14);
    h = THREE.MathUtils.lerp(0.2, h, t);
  }

  // Raised railway embankment running along z = -2 (slight gentle slope)
  const distRail = Math.abs(z + 2);
  if (distRail < 3.6 && x > -46 && x < 44) {
    const railBlend = 1 - THREE.MathUtils.smoothstep(distRail, 1.5, 3.6);
    h += railBlend * 0.38;
  }

  return h;
}

export class CollisionWorld {
  public boxes: BoxCollider[] = [];
  public cylinders: CylinderCollider[] = [];

  public addBox(collider: BoxCollider) {
    this.boxes.push(collider);
  }

  public addCylinder(collider: CylinderCollider) {
    this.cylinders.push(collider);
  }

  public getBox(id: string): BoxCollider | undefined {
    return this.boxes.find((b) => b.id === id);
  }

  public setBoxEnabled(id: string, enabled: boolean) {
    const b = this.boxes.find((box) => box.id === id);
    if (b) b.enabled = enabled;
  }

  public clear() {
    this.boxes.length = 0;
    this.cylinders.length = 0;
  }

  /**
   * Computes highest walkable surface under (x, z) that is at or below feetY + stepUp.
   */
  public getSupportHeight(x: number, z: number, feetY: number, radius: number): number {
    let supportY = groundHeightAt(x, z);
    const stepUp = 0.45;

    for (let i = 0; i < this.boxes.length; i++) {
      const b = this.boxes[i];
      if (b.enabled === false || !b.walkable) continue;
      if (
        x + radius * 0.65 > b.minX &&
        x - radius * 0.65 < b.maxX &&
        z + radius * 0.65 > b.minZ &&
        z - radius * 0.65 < b.maxZ
      ) {
        if (b.maxY <= feetY + stepUp && b.maxY > supportY) {
          supportY = b.maxY;
        }
      }
    }

    for (let i = 0; i < this.cylinders.length; i++) {
      const c = this.cylinders[i];
      if (c.enabled === false || !c.walkable) continue;
      const dx = x - c.x;
      const dz = z - c.z;
      if (dx * dx + dz * dz < (c.radius + radius * 0.5) ** 2) {
        if (c.maxY <= feetY + stepUp && c.maxY > supportY) {
          supportY = c.maxY;
        }
      }
    }

    return supportY;
  }

  /**
   * Advances horizontal movement in collision-sized steps so fast movement
   * cannot skip through a collider between frames.
   */
  public moveHorizontal(
    pos: THREE.Vector3,
    deltaX: number,
    deltaZ: number,
    radius: number,
    playerHeight: number,
    allowStepUp = true
  ): void {
    const maxStep = Math.max(radius * 0.5, 0.05);
    const steps = Math.max(1, Math.ceil(Math.max(Math.abs(deltaX), Math.abs(deltaZ)) / maxStep));
    const stepX = deltaX / steps;
    const stepZ = deltaZ / steps;

    for (let i = 0; i < steps; i++) {
      pos.x += stepX;
      pos.z += stepZ;
      this.resolveHorizontal(pos, radius, playerHeight, allowStepUp);
    }
  }

  /**
   * Resolves vertical crossings against solid tops and undersides.
   */
  public resolveVertical(
    pos: THREE.Vector3,
    previousFeetY: number,
    radius: number,
    playerHeight: number
  ): 'landed' | 'ceiling' | null {
    const nextFeetY = pos.y;
    const epsilon = 1e-4;

    if (nextFeetY < previousFeetY) {
      let landingY = Number.NEGATIVE_INFINITY;
      const groundY = groundHeightAt(pos.x, pos.z);
      if (previousFeetY >= groundY - epsilon && nextFeetY <= groundY) {
        landingY = groundY;
      }

      for (let i = 0; i < this.boxes.length; i++) {
        const b = this.boxes[i];
        if (b.enabled === false || b.maxY > previousFeetY + epsilon || b.maxY < nextFeetY) continue;
        const closestX = Math.max(b.minX, Math.min(pos.x, b.maxX));
        const closestZ = Math.max(b.minZ, Math.min(pos.z, b.maxZ));
        const dx = pos.x - closestX;
        const dz = pos.z - closestZ;
        if (dx * dx + dz * dz <= radius * radius && b.maxY > landingY) {
          landingY = b.maxY;
        }
      }

      for (let i = 0; i < this.cylinders.length; i++) {
        const c = this.cylinders[i];
        if (c.enabled === false || c.maxY > previousFeetY + epsilon || c.maxY < nextFeetY) continue;
        const dx = pos.x - c.x;
        const dz = pos.z - c.z;
        const combinedRadius = radius + c.radius;
        if (dx * dx + dz * dz <= combinedRadius * combinedRadius && c.maxY > landingY) {
          landingY = c.maxY;
        }
      }

      if (Number.isFinite(landingY)) {
        pos.y = landingY;
        return 'landed';
      }
    } else if (nextFeetY > previousFeetY) {
      let ceilingY = Number.POSITIVE_INFINITY;
      const previousHeadY = previousFeetY + playerHeight;
      const nextHeadY = nextFeetY + playerHeight;

      for (let i = 0; i < this.boxes.length; i++) {
        const b = this.boxes[i];
        if (
          b.enabled === false ||
          b.minY < previousHeadY - epsilon ||
          b.minY > nextHeadY ||
          b.minY >= ceilingY
        ) continue;
        const closestX = Math.max(b.minX, Math.min(pos.x, b.maxX));
        const closestZ = Math.max(b.minZ, Math.min(pos.z, b.maxZ));
        const dx = pos.x - closestX;
        const dz = pos.z - closestZ;
        if (dx * dx + dz * dz <= radius * radius) ceilingY = b.minY;
      }

      for (let i = 0; i < this.cylinders.length; i++) {
        const c = this.cylinders[i];
        if (
          c.enabled === false ||
          c.minY < previousHeadY - epsilon ||
          c.minY > nextHeadY ||
          c.minY >= ceilingY
        ) continue;
        const dx = pos.x - c.x;
        const dz = pos.z - c.z;
        const combinedRadius = radius + c.radius;
        if (dx * dx + dz * dz <= combinedRadius * combinedRadius) ceilingY = c.minY;
      }

      if (Number.isFinite(ceilingY)) {
        pos.y = ceilingY - playerHeight;
        return 'ceiling';
      }
    }

    return null;
  }

  /**
   * Resolves horizontal circle-vs-AABB and circle-vs-cylinder collisions
   * so the player slides smoothly along obstacles.
   */
  public resolveHorizontal(
    pos: THREE.Vector3,
    radius: number,
    playerHeight: number,
    allowStepUp = true
  ): void {
    const feetY = pos.y;
    const headY = pos.y + playerHeight;
    const stepAllowance = 0.32;

    // Two iterations for clean corner sliding
    for (let iter = 0; iter < 2; iter++) {
      for (let i = 0; i < this.boxes.length; i++) {
        const b = this.boxes[i];
        if (b.enabled === false) continue;
        // Skip if player is cleanly above or below collider
        if ((allowStepUp && b.walkable && feetY >= b.maxY - stepAllowance) || headY <= b.minY) continue;

        const closestX = Math.max(b.minX, Math.min(pos.x, b.maxX));
        const closestZ = Math.max(b.minZ, Math.min(pos.z, b.maxZ));
        const dx = pos.x - closestX;
        const dz = pos.z - closestZ;
        const distSq = dx * dx + dz * dz;

        if (distSq < radius * radius) {
          if (distSq > 1e-6) {
            const dist = Math.sqrt(distSq);
            const overlap = radius - dist;
            pos.x += (dx / dist) * overlap;
            pos.z += (dz / dist) * overlap;
          } else {
            // Center is inside box: push out along minimum penetration axis
            const penLeft = Math.abs(pos.x - b.minX);
            const penRight = Math.abs(b.maxX - pos.x);
            const penTop = Math.abs(pos.z - b.minZ);
            const penBottom = Math.abs(b.maxZ - pos.z);
            const minPen = Math.min(penLeft, penRight, penTop, penBottom);
            if (minPen === penLeft) pos.x = b.minX - radius;
            else if (minPen === penRight) pos.x = b.maxX + radius;
            else if (minPen === penTop) pos.z = b.minZ - radius;
            else pos.z = b.maxZ + radius;
          }
        }
      }

      for (let i = 0; i < this.cylinders.length; i++) {
        const c = this.cylinders[i];
        if (c.enabled === false) continue;
        if ((allowStepUp && c.walkable && feetY >= c.maxY - stepAllowance) || headY <= c.minY) continue;

        const dx = pos.x - c.x;
        const dz = pos.z - c.z;
        const minDist = radius + c.radius;
        const distSq = dx * dx + dz * dz;
        if (distSq < minDist * minDist) {
          if (distSq > 1e-6) {
            const dist = Math.sqrt(distSq);
            const overlap = minDist - dist;
            pos.x += (dx / dist) * overlap;
            pos.z += (dz / dist) * overlap;
          } else {
            pos.x = c.x + minDist;
          }
        }
      }
    }
  }
}
