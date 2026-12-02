// Node check of the WebAssembly build: node js/check.mjs <in.zgy> <out.zgy> [snr]
// Prints JSON about <in.zgy>; writes a test volume to <out.zgy> (value = (7i+13j+3k) % 101 - 50).
import { readFileSync, writeFileSync } from "node:fs";
import { initSync, SeismicReader, SeismicWriter } from "./pkg/zgyfast.js";

initSync({ module: readFileSync(new URL("./pkg/zgyfast_bg.wasm", import.meta.url)) });

const [inFile, outFile, snr] = process.argv.slice(2);
const r = new SeismicReader(readFileSync(inFile));
const info = {
  size: [r.nIlines, r.nXlines, r.nSamples],
  ilines: [...r.ilines], xlines: [...r.xlines], samples: [...r.samples],
  corners: r.corners ? [...r.corners] : null, nlods: r.nlods,
  volume: [...r.readVolume()],
  inline1: [...r.readInline(1)], crossline2: [...r.readCrossline(2)],
  zslice3: [...r.readZslice(3)], trace4: [...r.getTrace(4)],
  sub: [...r.readSubvolume(1, 3, 0, 2, 10, 20)],
};
r.free();

const size = [70, 80, 90];
const data = new Float32Array(size[0] * size[1] * size[2]);
for (let i = 0, n = 0; i < size[0]; i++)
  for (let j = 0; j < size[1]; j++)
    for (let k = 0; k < size[2]; k++) data[n++] = ((7 * i + 13 * j + 3 * k) % 101) - 50;
const w = new SeismicWriter(size, 0, 4, [100, 200], [1, 2], [0, 0, 700, 0, 0, 1600, 700, 1600],
                            undefined, undefined, snr ? Number(snr) : undefined);
w.writeVolume(data);
writeFileSync(outFile, w.finish());
console.log(JSON.stringify(info));
