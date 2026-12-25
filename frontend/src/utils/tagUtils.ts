import { MAX_DANBOORU_TAGS } from '../api/types';

export interface TagPreset {
  label: string;
  tags: string;
}

export const DANBOORU_PRESETS: TagPreset[] = [
  {
    label: 'Studio Portrait',
    tags: '1girl, solo, looking at viewer, gentle smile, long hair, black hair, blue eyes, white collared shirt, warm rim light, soft shadows, upper body, clean studio backdrop, painterly, high detail',
  },
  {
    label: 'Rainy Dusk',
    tags: '1girl, solo, standing, umbrella, rain, dusk, amber streetlamp, wet pavement, short hair, navy coat, scarf, moody lighting, overcast sky, atmospheric, cinematic composition',
  },
  {
    label: 'Sunlit Courtyard',
    tags: '1girl, solo, dappled sunlight, golden hour, blonde hair, hair ribbon, white sundress, stone archway, foliage, lens warmth, wind, floating petals, serene expression, depth of field',
  },
  {
    label: 'Monochrome Ink',
    tags: '1girl, solo, profile, monochrome, greyscale, ink wash, flowing hair, kimono, crescent moon, paper texture, minimalist composition, high contrast, fine linework, traditional media',
  },
];

export function parseDanbooruTags(input: string): string[] {
  return input
    .split(',')
    .map((token) => token.trim())
    .filter((token) => token.length > 0);
}

export function countDanbooruTags(input: string): number {
  return parseDanbooruTags(input).length;
}

export function deduplicateTags(input: string): string {
  const seen = new Set<string>();
  const unique: string[] = [];
  for (const tag of parseDanbooruTags(input)) {
    const key = tag.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(tag);
    }
  }
  return unique.join(', ');
}

export function isOverTagLimit(input: string): boolean {
  return countDanbooruTags(input) > MAX_DANBOORU_TAGS;
}