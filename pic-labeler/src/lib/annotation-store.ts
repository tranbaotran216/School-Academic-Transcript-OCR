import { get, set, del } from "idb-keyval";
import type { ProjectState, ImageAnnotation } from "./annotation-types";

const PROJECT_KEY = "annotation-project";

export async function saveProject(state: ProjectState): Promise<void> {
  await set(PROJECT_KEY, state);
}

export async function loadProject(): Promise<ProjectState | null> {
  const data = await get<ProjectState>(PROJECT_KEY);
  return data ?? null;
}

export async function clearProject(): Promise<void> {
  await del(PROJECT_KEY);
}

// Store image blobs separately to avoid bloating the main state
const IMAGE_PREFIX = "img-blob-";

export async function saveImageBlob(
  filename: string,
  blob: Blob
): Promise<void> {
  await set(IMAGE_PREFIX + filename, blob);
}

export async function loadImageBlob(
  filename: string
): Promise<Blob | null> {
  const data = await get<Blob>(IMAGE_PREFIX + filename);
  return data ?? null;
}

export async function clearImageBlobs(filenames: string[]): Promise<void> {
  for (const f of filenames) {
    await del(IMAGE_PREFIX + f);
  }
}
