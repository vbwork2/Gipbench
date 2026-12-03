export const rate = 16000;
export const maxSeconds = 180;
export const maxBytes = 50_000_000;

export async function decodeAudio(blob) {
  if (!blob.size || blob.size > maxBytes) throw new Error("Tệp audio phải có dung lượng từ 1 byte đến 50 MB.");
  const context = new OfflineAudioContext(1, 1, rate);
  let buffer;
  try {
    buffer = await context.decodeAudioData(await blob.arrayBuffer());
  } catch {
    throw new Error("Trình duyệt không đọc được tệp này. Hãy thử WAV hoặc MP3.");
  }
  if (!buffer.length || buffer.duration > maxSeconds) throw new Error("Audio phải dài tối đa 3 phút.");
  const channel = new Float32Array(buffer.length);
  for (let index = 0; index < buffer.numberOfChannels; index += 1) {
    const input = buffer.getChannelData(index);
    for (let frame = 0; frame < input.length; frame += 1) {
      channel[frame] += input[frame] / buffer.numberOfChannels;
    }
  }
  return channel;
}

export function segmentAudio(samples) {
  const min = 5 * rate;
  const max = 9 * rate;
  const window = rate / 5;
  const parts = [];
  let from = 0;
  while (samples.length - from > max) {
    let to = from + min;
    let lowestEnergy = Infinity;
    // Choose a quiet boundary and give every model the same audio range.
    const lastCut = Math.min(from + max, samples.length - 2 * rate);
    for (let cut = to; cut <= lastCut; cut += window) {
      let energy = 0;
      for (let frame = cut - window / 2; frame < cut + window / 2; frame += 4) {
        energy += samples[frame] ** 2;
      }
      if (energy <= lowestEnergy) {
        lowestEnergy = energy;
        to = cut;
      }
    }
    parts.push({ from, to });
    from = to;
  }
  parts.push({ from, to: samples.length });
  return parts;
}
