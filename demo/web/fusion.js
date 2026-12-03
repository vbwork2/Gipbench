// Browser adaptation of scripts/experiments/vietnote_hybrid_fusion.py.
const boilerplate = /hãy\s+subscribe|đăng\s+ký\s+kênh|cảm\s+ơn\s+các\s+bạn\s+đã\s+theo\s+dõi|ghiền\s+mì\s+gõ|la\s+la\s+school/giu;
const foreign = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Script=Thai}\p{Script=Cyrillic}]/u;
const vietnamese = /^(?:ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?(?:oai|oao|oay|oeo|uay|uoi|uou|uya|uye|uyu|ieu|yeu|ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|oo|ua|ue|ui|uo|uu|uy|ya|ye|[aeiouy])(?:ch|ng|nh|[cmnpt])?$/;

const words = (text) => text.normalize("NFC").toLowerCase().match(/[\p{L}\p{N}]+(?:'[\p{L}\p{N}]+)*/gu) || [];
const strip = (text) => text.normalize("NFD").replace(/\p{Mn}/gu, "").replaceAll("đ", "d");
const english = (word) => /^[a-z]{2,}$/.test(word) && !vietnamese.test(word);

function repeated(tokens) {
  for (const size of [1, 2, 3]) {
    for (let start = 0; start + size * 4 <= tokens.length; start += 1) {
      const gram = tokens.slice(start, start + size).join(" ");
      if ([1, 2, 3].every((offset) => tokens.slice(start + size * offset, start + size * (offset + 1)).join(" ") === gram)) return true;
    }
  }
  return false;
}

function distances(left, right) {
  const matrix = Array.from({ length: left.length + 1 }, (_, i) => [i]);
  matrix[0] = Array.from({ length: right.length + 1 }, (_, j) => j);
  for (let i = 1; i <= left.length; i += 1) {
    for (let j = 1; j <= right.length; j += 1) {
      matrix[i][j] = Math.min(matrix[i - 1][j - 1] + Number(left[i - 1] !== right[j - 1]), matrix[i - 1][j] + 1, matrix[i][j - 1] + 1);
    }
  }
  return matrix;
}

function align(left, right) {
  const matrix = distances(left, right);
  const pairs = [];
  let i = left.length;
  let j = right.length;
  while (i || j) {
    if (i && j && matrix[i][j] === matrix[i - 1][j - 1] + Number(left[i - 1] !== right[j - 1])) {
      i -= 1;
      j -= 1;
      pairs.push({ match: left[i] === right[j], i, j });
    } else if (i && matrix[i][j] === matrix[i - 1][j] + 1) {
      pairs.push({ i: --i });
    } else {
      pairs.push({ j: --j });
    }
  }
  return pairs.reverse();
}

const similarity = (a, b) => 1 - distances(a, b)[a.length][b.length] / Math.max(a.length, b.length, 1);

function isPlausible(left, right) {
  const a = strip(left.join(""));
  const b = strip(right.join(""));
  if (similarity(a, b) >= 0.30) return true;
  const consonants = /[bcdfghjklmnpqrstvwxz]/g;
  const ca = (a.match(consonants) || []).join("");
  const cb = (b.match(consonants) || []).join("");
  return Boolean(ca && cb && similarity(ca, cb) >= 0.40);
}

export function alignSplice(vietnote, whisper) {
  const left = words(vietnote);
  const right = words(whisper.replace(boilerplate, " ")).filter((word) => !foreign.test(word));
  if (!left.length || (repeated(right) && !repeated(left))) return vietnote;
  const known = new Set(left.filter(english));
  if (!right.some((word) => english(word) && !known.has(word))) return vietnote;
  const pairs = align(left.map(strip), right.map(strip));
  const result = [];
  let replaced = false;
  for (let index = 0; index < pairs.length;) {
    if (pairs[index].match) {
      result.push(left[pairs[index].i]);
      index += 1;
      continue;
    }
    const base = [];
    const donor = [];
    do {
      const { i, j } = pairs[index];
      if (i !== undefined) base.push(left[i]);
      if (j !== undefined) donor.push(right[j]);
      index += 1;
    } while (index < pairs.length && !pairs[index].match);
    const hasNewWord = donor.some((word) => english(word) && !base.includes(word));
    const safe = base.length
      ? donor.length <= Math.max(4, 2 * base.length + 1) && isPlausible(base, donor)
      : donor.length <= 2 && donor.every(english);
    if (hasNewWord && safe) {
      result.push(...donor);
      replaced = true;
    } else {
      result.push(...base);
    }
  }
  return replaced ? result.join(" ") : vietnote;
}
