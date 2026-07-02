export type CellCoordinate = [number, number, number, number];

export function shouldSkipDetectedBox<T extends { coordinate: CellCoordinate }>(
  existingBoxes: T[],
  detectedBox: { coordinate: CellCoordinate },
  duplicateIouThreshold = 0.8,
): boolean {
  return existingBoxes.some(
    (existing) =>
      coordinatesAreNearlyIdentical(existing.coordinate, detectedBox.coordinate) ||
      coordinateIou(existing.coordinate, detectedBox.coordinate) > duplicateIouThreshold,
  );
}

export function coordinateIou(a: CellCoordinate, b: CellCoordinate): number {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (intersection === 0) return 0;

  const union = coordinateArea(a) + coordinateArea(b) - intersection;
  return union > 0 ? intersection / union : 0;
}

function coordinateArea(coordinate: CellCoordinate): number {
  return Math.max(0, coordinate[2] - coordinate[0]) * Math.max(0, coordinate[3] - coordinate[1]);
}

function coordinatesAreNearlyIdentical(a: CellCoordinate, b: CellCoordinate): boolean {
  return (
    Math.abs(a[0] - b[0]) <= 2 &&
    Math.abs(a[1] - b[1]) <= 2 &&
    Math.abs(a[2] - b[2]) <= 2 &&
    Math.abs(a[3] - b[3]) <= 2
  );
}
