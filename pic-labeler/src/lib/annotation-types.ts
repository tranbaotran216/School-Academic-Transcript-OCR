// Core types for the annotation tool

export interface BBox {
  id: string;
  label: string;
  /** [x1, y1, x2, y2] in original image coordinates */
  coordinate: [number, number, number, number];
}

export type ImageStatus = "unlabeled" | "in_progress" | "completed";

export interface ImageAnnotation {
  filename: string;
  boxes: BBox[];
  status: ImageStatus;
  naturalWidth: number;
  naturalHeight: number;
}

export interface AnnotationJson {
  input_path: string;
  boxes: Array<{
    label: string;
    coordinate: [number, number, number, number];
  }>;
}

export interface ProjectState {
  imageFiles: string[];
  currentIndex: number;
  annotations: Record<string, ImageAnnotation>;
}
