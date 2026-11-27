/** Small deterministic grayscale CLAHE implementation for 256×256 X-rays. */
export function applyClientClahe(source: ImageData, clipLimit = 2, tileGridSize = 8): ImageData {
  const { width, height, data } = source;
  const tiles = Math.max(1, Math.min(16, Math.round(tileGridSize)));
  const tileWidth = Math.ceil(width / tiles), tileHeight = Math.ceil(height / tiles);
  const luts: Uint8Array[] = [];
  for (let ty = 0; ty < tiles; ty++) for (let tx = 0; tx < tiles; tx++) {
    const x0 = tx * tileWidth, y0 = ty * tileHeight, x1 = Math.min(width, x0 + tileWidth), y1 = Math.min(height, y0 + tileHeight);
    const histogram = new Uint32Array(256);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
      const i = (y * width + x) * 4;
      const gray = Math.round(.299 * data[i] + .587 * data[i + 1] + .114 * data[i + 2]); histogram[gray]++;
    }
    const area = Math.max(1, (x1 - x0) * (y1 - y0)), cap = Math.max(1, Math.floor(Math.max(1, clipLimit) * area / 256));
    let excess = 0;
    for (let i = 0; i < 256; i++) if (histogram[i] > cap) { excess += histogram[i] - cap; histogram[i] = cap; }
    const each = Math.floor(excess / 256), remainder = excess - each * 256;
    if (each) for (let i = 0; i < 256; i++) histogram[i] += each;
    for (let i = 0; i < remainder; i++) histogram[Math.floor(i * 256 / remainder)]++;
    const lut = new Uint8Array(256); let cumulative = 0;
    for (let i = 0; i < 256; i++) { cumulative += histogram[i]; lut[i] = Math.max(0, Math.min(255, Math.round(cumulative * 255 / area))); }
    luts.push(lut);
  }
  const output = new ImageData(width, height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = (y * width + x) * 4, gray = Math.round(.299 * data[i] + .587 * data[i + 1] + .114 * data[i + 2]);
    const gx = Math.max(0, Math.min(tiles - 1, (x + .5) / tileWidth - .5));
    const gy = Math.max(0, Math.min(tiles - 1, (y + .5) / tileHeight - .5));
    const tx0 = Math.floor(gx), ty0 = Math.floor(gy);
    const tx1 = Math.min(tiles - 1, tx0 + 1), ty1 = Math.min(tiles - 1, ty0 + 1);
    const fx = gx - tx0, fy = gy - ty0;
    const a = luts[ty0 * tiles + tx0][gray], b = luts[ty0 * tiles + tx1][gray], c = luts[ty1 * tiles + tx0][gray], d = luts[ty1 * tiles + tx1][gray];
    const value = Math.round((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy);
    output.data[i] = output.data[i + 1] = output.data[i + 2] = value; output.data[i + 3] = 255;
  }
  return output;
}
